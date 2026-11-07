//! Streams one `results*.mat` file's sentences into the L2 layout, one sentence at a time.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::Serialize;
use zte_store::{BlobWriter, FileEntry, NpyWriter, StoreError};

use super::census::{CELL, Census};
use super::layout::{
  self, ALIGNMENT_NONE, EEG_CHANNELS, ET_CHANNELS, EtKind, LAYOUT_VERSION, NO_REF, NONE, SegmentKind, Source, kind,
  node, segment, sentence,
};
use super::placement::{Placement, place};
use super::report::{BlockCounts, FieldCounts, FileReport, SampleCounts, SegmentCounts};
use crate::error::IngestError;
use crate::mat::{Data, Dims, Numeric, StructElement, Value};

/// What a path pattern means to the sample layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Special {
  None,
  Sentence,
  Eeg,
  Et,
}

/// A sentence's EEG rows, kept while its neighbours' segments are placed.
struct Buffer {
  sentence: u32,
  start: u64,
  data: Vec<f32>,
}

/// A segment of the current or previous sentence waiting for the next sentence's buffer.
struct Pending {
  row: usize,
  data: Vec<f32>,
}

/// Writes one file's L2 artifact into a staging directory.
///
/// Segments of sentence `i` are placed once sentence `i + 1` has been read, because their bytes may sit in its
/// buffer (a block of `resultsZJS_NR.mat` does exactly that); memory holds three sentence buffers and two sentences' segments.
pub struct L2Writer {
  dir: PathBuf,
  census: Census,
  root: u32,
  root_fields: Vec<u32>,
  special: Vec<Special>,
  eeg: NpyWriter<f32>,
  eeg_rows: u64,
  own: NpyWriter<f32>,
  own_rows: u64,
  et: NpyWriter<f32>,
  et_rows: u64,
  blob: BlobWriter,
  blob_len: u64,
  blocks: Vec<[u64; 2]>,
  block_ids: HashMap<[u8; 32], u32>,
  block_values: u64,
  block_bytes: u64,
  nodes: Vec<[u32; node::WIDTH]>,
  kinds: Vec<[u8; kind::WIDTH]>,
  dims: Vec<u32>,
  sentences: Vec<[u64; sentence::WIDTH]>,
  segments: Vec<[i64; segment::WIDTH]>,
  slots: HashMap<(u32, u32), usize>,
  older: Option<Buffer>,
  previous: Option<Buffer>,
  current: Option<Buffer>,
  waiting: Vec<Pending>,
  pending: Vec<Pending>,
  segment_rows: u64,
  shifted: BTreeMap<i64, Vec<u64>>,
}

impl L2Writer {
  /// Starts an artifact in `dir` for the struct array `name` with dims `dims` and fields `fields`.
  ///
  /// # Errors
  ///
  /// [`IngestError::Store`] if a streamed column or the value blob cannot be created in `dir`.
  pub fn create(dir: &Path, name: &str, dims: &Dims, fields: &[String]) -> Result<Self, IngestError> {
    let mut census = Census::new();
    let root = census.root(name);
    // The root is recorded as a struct without its elements, which arrive one at a time through `push`.
    let (set, root_fields) = census.record_root(root, dims, fields);
    let mut writer = Self {
      dir: dir.to_path_buf(),
      census,
      root,
      root_fields,
      special: Vec::new(),
      eeg: NpyWriter::create(dir, layout::EEG, &[EEG_CHANNELS as u64])?,
      eeg_rows: 0,
      own: NpyWriter::create(dir, layout::EEG_OWN, &[EEG_CHANNELS as u64])?,
      own_rows: 0,
      et: NpyWriter::create(dir, layout::ET, &[ET_CHANNELS as u64])?,
      et_rows: 0,
      blob: BlobWriter::create(dir, layout::FIELDS_BLOB)?,
      blob_len: 0,
      blocks: Vec::new(),
      block_ids: HashMap::new(),
      block_values: 0,
      block_bytes: 0,
      nodes: Vec::new(),
      kinds: Vec::new(),
      dims: Vec::new(),
      sentences: Vec::new(),
      segments: Vec::new(),
      slots: HashMap::new(),
      older: None,
      previous: None,
      current: None,
      waiting: Vec::new(),
      pending: Vec::new(),
      segment_rows: 0,
      shifted: BTreeMap::new(),
    };

    let (dims_start, ndims) = writer.push_dims(Some(dims));
    let mut row = [NO_REF; node::WIDTH];
    row[node::PATH] = root;
    row[node::DIMS_START] = dims_start;
    row[node::NDIMS] = ndims;
    row[node::AUX] = set;
    let mut kinds = [0; kind::WIDTH];
    kinds[kind::CLASS] = crate::mat::ArrayClass::Struct.code();
    writer.nodes.push(row);
    writer.kinds.push(kinds);

    Ok(writer)
  }

  /// Sentences pushed so far.
  #[must_use]
  pub fn sentences(&self) -> usize {
    self.sentences.len()
  }

  /// Writes one sentence (one element of the root struct array).
  ///
  /// # Errors
  ///
  /// [`IngestError::Store`] or [`IngestError::Io`] if writing a column or the value blob fails.
  pub fn push(&mut self, element: StructElement) -> Result<(), IngestError> {
    let index = dense(self.sentences.len());
    self.slots.clear();
    let start = self.eeg_rows;

    for (field, value) in element.into_values().into_iter().enumerate() {
      let path = self.root_fields.get(field).copied().unwrap_or(NO_REF);
      self.emit(value, path, 0, index, index, index)?;
    }

    let rows = self
      .current
      .as_ref()
      .map_or(0, |b| (b.data.len() / EEG_CHANNELS) as u64);
    let mut row = [0; sentence::WIDTH];
    row[sentence::EEG_START] = start;
    row[sentence::ROWS] = rows;
    row[sentence::HAS_RAW] = u64::from(self.current.is_some());
    self.sentences.push(row);

    // Sentence i - 1 can now be searched in its own buffer and both neighbours'.
    let waiting = std::mem::take(&mut self.waiting);
    self.place_all(waiting, index.wrapping_sub(1))?;
    self.older = self.previous.take();
    self.previous = self.current.take();
    self.waiting = std::mem::take(&mut self.pending);

    Ok(())
  }

  /// Places the last sentence's segments, writes the tables, schema and report, and returns the streamed files'
  /// entries (the rest of the artifact is hashed by the store).
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] or [`IngestError::Json`] if the schema or report cannot be written, and
  /// [`IngestError::Store`] if a table or streamed column cannot be finished.
  pub fn finish(mut self) -> Result<(Vec<FileEntry>, FileReport), IngestError> {
    // Between pushes `previous` holds the last sentence's buffer and `older` the one before; there is no next.
    let last = dense(self.sentences.len()).wrapping_sub(1);
    let (own, before) = (self.previous.take(), self.older.take());
    let waiting = std::mem::take(&mut self.waiting);
    self.place_with(waiting, last, [own.as_ref(), None, before.as_ref()])?;
    self.census.finish();

    let dir = self.dir.clone();
    let report = self.report();
    write_json(&dir.join(layout::SCHEMA), &self.schema())?;
    write_json(&dir.join(layout::REPORT), &report)?;
    let mut entries = vec![
      table(&dir, layout::SENTENCES, &self.sentences)?,
      table(&dir, layout::SEGMENTS, &self.segments)?,
      table(&dir, layout::FIELDS_INDEX, &self.nodes)?,
      table(&dir, layout::FIELDS_KINDS, &self.kinds)?,
      table(&dir, layout::FIELDS_BLOCKS, &self.blocks)?,
      NpyWriter::write_array(&dir, layout::FIELDS_DIMS, &[self.dims.len() as u64], &self.dims)?,
    ];
    entries.extend([
      self.eeg.finish()?,
      self.own.finish()?,
      self.et.finish()?,
      self.blob.finish()?,
    ]);

    Ok((entries, report))
  }

  fn special(&mut self, path: u32) -> Special {
    while self.special.len() <= path as usize {
      let pattern = self.census.pattern(dense(self.special.len()));
      self.special.push(match pattern {
        layout::RAW_DATA => Special::Sentence,
        layout::RAW_EEG => Special::Eeg,
        layout::RAW_ET => Special::Et,
        _ => Special::None,
      });
    }

    self.special[path as usize]
  }

  fn push_dims(&mut self, dims: Option<&Dims>) -> (u32, u32) {
    let start = dense(self.dims.len());
    let Some(dims) = dims else { return (start, 0) };
    self.dims.extend_from_slice(dims);

    (start, dense(dims.len()))
  }

  /// Writes `value` (and, for a container, everything inside it) as rows of the fields index; returns its row.
  fn emit(
    &mut self,
    value: Value,
    path: u32,
    parent: u32,
    sentence: u32,
    element: u32,
    owner: u32,
  ) -> Result<u32, IngestError> {
    let id = dense(self.nodes.len());
    self.census.record(path, &value);
    let (dims_start, ndims) = self.push_dims(value.dims());
    let mut row = [NO_REF; node::WIDTH];
    row[node::PATH] = path;
    row[node::PARENT] = parent;
    row[node::SENTENCE] = sentence;
    row[node::ELEMENT] = element;
    row[node::DIMS_START] = dims_start;
    row[node::NDIMS] = ndims;
    let mut kinds = [0; kind::WIDTH];
    kinds[kind::CLASS] = value.class().map_or(0, crate::mat::ArrayClass::code);
    let numel = value.numel();
    let special = self.special(path);
    let mut samples = false;

    match value {
      Value::Empty => self.leaf(row, kinds),
      Value::Numeric(numeric) => {
        kinds[kind::STORAGE] = storage_code(numeric.storage);
        if let Some((storage, _)) = &numeric.imag {
          kinds[kind::FLAGS] |= kind::COMPLEX;
          kinds[kind::IMAG_STORAGE] = storage_code(*storage);
        }
        if numel > 0 {
          let (source, reference) = match self.samples(numeric, special, sentence, owner, element, id)? {
            Ok(placed) => {
              samples = true;
              placed
            }
            Err(numeric) => {
              if let Some((_, imag)) = &numeric.imag {
                row[node::AUX] = self.block(imag.as_bytes())?;
              }
              (Source::Block, self.block(numeric.real.as_bytes())?)
            }
          };
          kinds[kind::SOURCE] = source as u8;
          row[node::REF] = reference;
        }
        self.leaf(row, kinds);
      }
      Value::Logical(logical) => {
        kinds[kind::FLAGS] |= kind::LOGICAL;
        kinds[kind::STORAGE] = storage_code(logical.storage);
        if numel > 0 {
          let bytes: Vec<u8> = logical.data.iter().map(|&b| u8::from(b)).collect();
          row[node::REF] = self.block(&bytes)?;
          kinds[kind::SOURCE] = Source::Block as u8;
        }
        self.leaf(row, kinds);
      }
      Value::Char(text) => {
        kinds[kind::STORAGE] = storage_code(text.storage);
        if numel > 0 {
          row[node::REF] = self.block(bytemuck::cast_slice(&text.units))?;
          kinds[kind::SOURCE] = Source::Block as u8;
        }
        self.leaf(row, kinds);
      }
      Value::Cell(cell) => {
        self.leaf(row, kinds);
        let items = self.census.child(path, CELL);
        for (index, item) in cell.items.into_iter().enumerate() {
          // A cell item's owner is the cell's own element: for `rawEEG{}`, the word.
          self.emit(item, items, id, sentence, dense(index), element)?;
        }
      }
      Value::Struct(s) => {
        let set = self.census.field_set(&s.fields);
        self.census.record_struct(path, set, s.len());
        row[node::AUX] = set;
        self.leaf(row, kinds);
        let ids: Vec<u32> = s.fields.iter().map(|name| self.census.child(path, name)).collect();
        if !ids.is_empty() {
          for (index, item) in s.values.into_iter().enumerate() {
            let (item_element, field) = (dense(index / ids.len()), index % ids.len());
            self.emit(item, ids[field], id, sentence, item_element, item_element)?;
          }
        }
      }
    }

    // A fixation slot whose value is not a sample matrix (a `1 x 1` double NaN, say) still gets its segment row, so
    // cell order lines up with `fixPositions`.
    if !samples && matches!(special, Special::Eeg | Special::Et) {
      self.note_other(special, sentence, owner, element, id);
    }

    Ok(id)
  }

  fn leaf(&mut self, row: [u32; node::WIDTH], kinds: [u8; kind::WIDTH]) {
    self.nodes.push(row);
    self.kinds.push(kinds);
  }

  /// Writes a non-empty numeric array to a sample file if its pattern and shape say it belongs there; otherwise
  /// hands it back for a value block.
  fn samples(
    &mut self,
    numeric: Numeric,
    special: Special,
    sentence: u32,
    owner: u32,
    cell: u32,
    id: u32,
  ) -> Result<Result<(Source, u32), Numeric>, IngestError> {
    let channels = match special {
      Special::Sentence | Special::Eeg => EEG_CHANNELS,
      Special::Et => ET_CHANNELS,
      Special::None => return Ok(Err(numeric)),
    };
    let shaped = numeric.imag.is_none() && numeric.dims.len() == 2 && numeric.dims[0] as usize == channels;
    let data = match numeric.real {
      Data::F32(data) if shaped => data,
      real => return Ok(Err(Numeric { real, ..numeric })),
    };
    let rows = (data.len() / channels) as u64;

    Ok(Ok(match special {
      Special::Sentence => {
        self.eeg.write(&data)?;
        self.current = Some(Buffer {
          sentence,
          start: self.eeg_rows,
          data,
        });
        self.eeg_rows += rows;
        (Source::Sentence, sentence)
      }
      Special::Eeg => {
        let slot = self.slot(sentence, owner, cell);
        self.segments[slot][segment::EEG_NODE] = i64::from(id);
        self.segment_rows += rows;
        self.pending.push(Pending { row: slot, data });
        (Source::Segment, dense(slot))
      }
      Special::Et | Special::None => {
        let slot = self.slot(sentence, owner, cell);
        let entry = &mut self.segments[slot];
        entry[segment::ET_KIND] = EtKind::Samples as i64;
        entry[segment::ET_START] = signed(self.et_rows);
        entry[segment::ET_ROWS] = signed(rows);
        entry[segment::ET_NODE] = i64::from(id);
        self.et.write(&data)?;
        self.et_rows += rows;
        (Source::Et, dense(slot))
      }
    }))
  }

  /// Records a segment slot whose value is not a sample matrix (a NaN placeholder, say).
  fn note_other(&mut self, special: Special, sentence: u32, owner: u32, cell: u32, id: u32) {
    match special {
      Special::Eeg => {
        let slot = self.slot(sentence, owner, cell);
        self.segments[slot][segment::KIND] = SegmentKind::Other as i64;
        self.segments[slot][segment::EEG_NODE] = i64::from(id);
      }
      Special::Et => {
        let slot = self.slot(sentence, owner, cell);
        self.segments[slot][segment::ET_KIND] = EtKind::Other as i64;
        self.segments[slot][segment::ET_NODE] = i64::from(id);
      }
      Special::Sentence | Special::None => {}
    }
  }

  /// The segment row of (word, cell) in the current sentence, created on first use.
  fn slot(&mut self, sentence: u32, word: u32, cell: u32) -> usize {
    if let Some(&slot) = self.slots.get(&(word, cell)) {
      return slot;
    }

    let mut row = [NONE; segment::WIDTH];
    row[segment::SENTENCE] = i64::from(sentence);
    row[segment::WORD] = i64::from(word);
    row[segment::CELL] = i64::from(cell);
    row[segment::KIND] = SegmentKind::Absent as i64;
    row[segment::ROWS_IN] = 0;
    row[segment::OWN_ROWS] = 0;
    row[segment::ALIGNMENT] = ALIGNMENT_NONE;
    row[segment::ET_KIND] = EtKind::Absent as i64;
    row[segment::ET_ROWS] = 0;
    let slot = self.segments.len();
    self.segments.push(row);
    self.slots.insert((word, cell), slot);

    slot
  }

  /// Places sentence `index`'s segments: its own buffer is `previous`, the next is `current`, the one before `older`.
  fn place_all(&mut self, waiting: Vec<Pending>, index: u32) -> Result<(), IngestError> {
    if waiting.is_empty() {
      return Ok(());
    }

    let (own, next, before) = (self.previous.take(), self.current.take(), self.older.take());
    let result = self.place_with(waiting, index, [own.as_ref(), next.as_ref(), before.as_ref()]);
    (self.previous, self.current, self.older) = (own, next, before);

    result
  }

  /// Places segments of sentence `index` in `buffers` (own, next, previous), writing what no buffer holds.
  fn place_with(
    &mut self,
    waiting: Vec<Pending>,
    index: u32,
    buffers: [Option<&Buffer>; 3],
  ) -> Result<(), IngestError> {
    // A buffer counts only if it really is sentence i, i + 1 or i - 1 (a sentence without rawData has none).
    let wanted = [Some(index), index.checked_add(1), index.checked_sub(1)];
    let buffers: Vec<Option<&Buffer>> = buffers
      .into_iter()
      .zip(wanted)
      .map(|(buffer, wanted)| buffer.filter(|b| Some(b.sentence) == wanted))
      .collect();
    let candidates: Vec<Option<&[f32]>> = buffers.iter().map(|b| b.map(|b| b.data.as_slice())).collect();

    for Pending { row, data } in waiting {
      let rows = data.len() / EEG_CHANNELS;
      let (found, start, rows_in) = match place(&data, &candidates, EEG_CHANNELS) {
        Placement::Slice { buffer, start } => (buffers[buffer], start, rows),
        Placement::PrefixSlice { buffer, start, rows_in } => (buffers[buffer], start, rows_in),
        Placement::Own => (None, 0, 0),
      };

      let entry = &mut self.segments[row];
      if let Some(found) = found {
        let alignment = i64::from(found.sentence) - i64::from(index);
        entry[segment::KIND] = if rows_in == rows {
          SegmentKind::Slice
        } else {
          SegmentKind::PrefixSlice
        } as i64;
        entry[segment::BUFFER] = i64::from(found.sentence);
        entry[segment::START] = signed(found.start + start as u64);
        entry[segment::ROWS_IN] = signed(rows_in as u64);
        entry[segment::ALIGNMENT] = alignment;
        if alignment != 0 {
          let shifted = self.shifted.entry(alignment).or_default();
          if shifted.last() != Some(&u64::from(index)) {
            shifted.push(u64::from(index));
          }
        }
      } else {
        entry[segment::KIND] = SegmentKind::Own as i64;
      }

      if rows_in < rows {
        entry[segment::OWN_START] = signed(self.own_rows);
        entry[segment::OWN_ROWS] = signed((rows - rows_in) as u64);
        self.own.write(&data[rows_in * EEG_CHANNELS..])?;
        self.own_rows += (rows - rows_in) as u64;
      }
    }

    Ok(())
  }

  /// Stores value bytes once: identical bytes (by BLAKE3) share one block.
  fn block(&mut self, bytes: &[u8]) -> Result<u32, IngestError> {
    self.block_values += 1;
    self.block_bytes += bytes.len() as u64;
    let hash = *blake3::hash(bytes).as_bytes();
    if let Some(&id) = self.block_ids.get(&hash) {
      return Ok(id);
    }

    let id = dense(self.blocks.len());
    self
      .blob
      .write_all(bytes)
      .map_err(|source| IngestError::io(self.dir.join(layout::FIELDS_BLOB), source))?;
    self.blocks.push([self.blob_len, bytes.len() as u64]);
    self.blob_len += bytes.len() as u64;
    self.block_ids.insert(hash, id);

    Ok(id)
  }

  fn report(&self) -> FileReport {
    let mut segments = SegmentCounts {
      slots: self.segments.len() as u64,
      ..SegmentCounts::default()
    };
    for row in &self.segments {
      if let Some(kind) = SegmentKind::from_code(row[segment::KIND]) {
        *segments.eeg.entry(kind.name().to_owned()).or_default() += 1;
      }
      if let Some(kind) = EtKind::from_code(row[segment::ET_KIND]) {
        *segments.et.entry(kind.name().to_owned()).or_default() += 1;
      }
      if matches!(
        SegmentKind::from_code(row[segment::KIND]),
        Some(SegmentKind::Slice | SegmentKind::PrefixSlice | SegmentKind::Own)
      ) {
        *segments
          .alignment
          .entry(alignment_name(row[segment::ALIGNMENT]))
          .or_default() += 1;
      }
    }
    segments.shifted_sentences = self
      .shifted
      .iter()
      .map(|(&alignment, sentences)| (alignment_name(alignment), sentences.clone()))
      .collect();

    let words = self
      .census
      .paths()
      .iter()
      .position(|p| p.pattern == layout::WORD)
      .map_or(0, |path| {
        self
          .census
          .struct_elements()
          .iter()
          .filter(|((p, _), _)| *p as usize == path)
          .map(|(_, &elements)| elements)
          .sum()
      });

    FileReport {
      layout: LAYOUT_VERSION,
      variable: self.census.pattern(self.root).to_owned(),
      sentences: self.sentences.len() as u64,
      sentences_with_raw: self.sentences.iter().filter(|s| s[sentence::HAS_RAW] == 1).count() as u64,
      words,
      values: self.nodes.len() as u64,
      samples: SampleCounts {
        eeg_rows: self.eeg_rows,
        eeg_own_rows: self.own_rows,
        et_rows: self.et_rows,
        segment_rows: self.segment_rows,
      },
      segments,
      blocks: BlockCounts {
        values: self.block_values,
        bytes: self.block_bytes,
        unique: self.blocks.len() as u64,
        unique_bytes: self.blob_len,
      },
      fields: self
        .census
        .paths()
        .iter()
        .map(|p| {
          (
            p.pattern.clone(),
            FieldCounts {
              present: p.present,
              zero: p.zero,
              empty: p.empty,
              missing: p.missing,
              nan: p.nan,
              with_nan: p.with_nan,
              non_ascii: p.non_ascii,
              replacement: p.replacement,
            },
          )
        })
        .collect(),
    }
  }

  fn schema(&self) -> Schema<'_> {
    Schema {
      layout: LAYOUT_VERSION,
      variable: self.census.pattern(self.root),
      paths: self
        .census
        .paths()
        .iter()
        .enumerate()
        .map(|(id, p)| SchemaPath {
          id,
          pattern: &p.pattern,
          classes: &p.classes,
          dims: &p.dims,
        })
        .collect(),
      field_sets: self.census.field_sets(),
      struct_elements: self
        .census
        .struct_elements()
        .iter()
        .map(|(&(path, field_set), &elements)| StructElements {
          path,
          field_set,
          elements,
        })
        .collect(),
      columns: Columns {
        sentences: &sentence::NAMES,
        segments: &segment::NAMES,
        fields_index: &node::NAMES,
        fields_kinds: &kind::NAMES,
        blocks: &["offset", "bytes"],
      },
      codes: Codes {
        source: Source::ALL.map(|s| match s {
          Source::None => "none",
          Source::Block => "block",
          Source::Sentence => "sentence",
          Source::Segment => "segment",
          Source::Et => "et",
        }),
        segment_kind: SegmentKind::ALL.map(SegmentKind::name),
        et_kind: EtKind::ALL.map(EtKind::name),
        alignment_none: ALIGNMENT_NONE,
        none: NONE,
        no_ref: NO_REF,
        flags: [("logical", kind::LOGICAL), ("complex", kind::COMPLEX)],
      },
    }
  }
}

/// `fields/schema.json`.
#[derive(Serialize)]
struct Schema<'a> {
  layout: u32,
  variable: &'a str,
  paths: Vec<SchemaPath<'a>>,
  field_sets: &'a [Vec<String>],
  struct_elements: Vec<StructElements>,
  columns: Columns,
  codes: Codes,
}

#[derive(Serialize)]
struct SchemaPath<'a> {
  id: usize,
  pattern: &'a str,
  classes: &'a BTreeMap<String, u64>,
  dims: &'a BTreeMap<usize, super::census::DimsRange>,
}

#[derive(Serialize)]
struct StructElements {
  path: u32,
  field_set: u32,
  elements: u64,
}

#[derive(Serialize)]
struct Columns {
  sentences: &'static [&'static str],
  segments: &'static [&'static str],
  fields_index: &'static [&'static str],
  fields_kinds: &'static [&'static str],
  blocks: &'static [&'static str],
}

#[derive(Serialize)]
struct Codes {
  source: [&'static str; 5],
  segment_kind: [&'static str; 5],
  et_kind: [&'static str; 3],
  alignment_none: i64,
  none: i64,
  no_ref: u32,
  flags: [(&'static str, u8); 2],
}

fn alignment_name(alignment: i64) -> String {
  match alignment {
    ALIGNMENT_NONE => "none".to_owned(),
    a if a > 0 => format!("+{a}"),
    a => a.to_string(),
  }
}

fn storage_code(storage: crate::mat::DataType) -> u8 {
  u8::try_from(storage.code()).unwrap_or(u8::MAX)
}

// Rows, offsets and ids of one file stay far below 2^31; saturating keeps a broken file from wrapping silently.
fn dense(len: usize) -> u32 {
  u32::try_from(len).unwrap_or(u32::MAX)
}

fn signed(value: u64) -> i64 {
  i64::try_from(value).unwrap_or(i64::MAX)
}

fn table<T: zte_store::NpyDtype, const W: usize>(
  dir: &Path,
  relative: &str,
  rows: &[[T; W]],
) -> Result<FileEntry, StoreError>
where
  [T; W]: bytemuck::Pod,
{
  NpyWriter::<T>::write_array(
    dir,
    relative,
    &[rows.len() as u64, W as u64],
    bytemuck::cast_slice(rows),
  )
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), IngestError> {
  let mut text = serde_json::to_vec_pretty(value).map_err(|source| IngestError::Json {
    path: path.to_path_buf(),
    source,
  })?;
  text.push(b'\n');
  fs::write(path, text).map_err(|source| IngestError::io(path, source))
}
