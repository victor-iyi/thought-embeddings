//! Streams one `results*.mat` file's sentences into the L2 layout, one sentence at a time.
//!
//! [`L2Writer`] takes the root struct array's elements as the MAT reader yields them, so a file of several GB is
//! parsed with three sentence buffers in memory. [`write_l2`](super::write_l2) drives it for a whole file;
//! [`L2Writer`]'s own example drives it by hand.
//!
//! # Examples
//!
//! A one-sentence file whose `rawData` is `105 x 3`, written to L2: the report counts its sentence and EEG rows.
//!
//! ```
//! # use the_ingest::mat::testing::{WriteOptions, write_mat};
//! # use the_ingest::mat::{Char, Data, Numeric, Struct, Value};
//! # let sentences = Value::Struct(Struct {
//! #   dims: [1, 1].into(),
//! #   fields: vec!["content".to_owned(), "rawData".to_owned()],
//! #   values: vec![
//! #     Value::Char(Char::from_text("One.")),
//! #     Value::Numeric(Numeric::new([105, 3], Data::F32((0..315_u16).map(f32::from).collect()))),
//! #   ],
//! # });
//! # let bytes = write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?;
//! # let work = tempfile::tempdir()?;
//! use the_data::zuco1::write_l2;
//!
//! let dir = work.path().join("l2");
//! let source = std::io::Cursor::new(bytes);
//! let (_entries, report) = write_l2(source, "resultsZAB_NR.mat".as_ref(), &dir, &the_store::Cancel::new(), &mut |_| {})?;
//! assert_eq!((report.sentences, report.sentences_with_raw), (1, 1));
//! assert_eq!(report.samples.eeg_rows, 3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::Serialize;
use the_store::{BlobWriter, FileEntry, NpyWriter, StoreError};

use super::layout::{
  self, ALIGNMENT_NONE, EEG_CHANNELS, ET_CHANNELS, EtKind, Frame, LAYOUT_VERSION, NO_REF, NONE, Precision, SegmentKind,
  Source, block, kind, node, segment, sentence,
};
use super::placement::{Placement, place};
use super::report::{BlockCounts, FieldCounts, FileReport, SampleCounts, SegmentCounts};
use the_adapter::IngestError;
use the_adapter::mat::{CELL, Census};
use the_adapter::mat::{Data, Dims, Numeric, StructElement, Value};

/// What a path pattern means to the sample layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Special {
  /// An ordinary value: a block, or nothing.
  None,
  /// `sentenceData.rawData`: a sentence buffer for `samples/eeg.npy`.
  Sentence,
  /// `sentenceData.word.rawEEG{}`: a fixation's EEG segment, placed against the sentence buffers.
  Eeg,
  /// `sentenceData.word.rawET{}`: a fixation's eye tracking, for `samples/et.npy`.
  Et,
}

/// One sample matrix's values, time-major, in the file's [`Precision`].
enum Samples {
  /// `single` values.
  Single(Vec<f32>),
  /// `double` values.
  Double(Vec<f64>),
}

impl Samples {
  /// Values held.
  fn len(&self) -> usize {
    match self {
      Self::Single(v) => v.len(),
      Self::Double(v) => v.len(),
    }
  }
}

/// A sample column being written, in the file's [`Precision`].
enum Column {
  /// `f32` rows.
  Single(NpyWriter<f32>),
  /// `f64` rows.
  Double(NpyWriter<f64>),
}

impl Column {
  /// Starts the `(rows, channels)` column `relative` in `dir`.
  fn create(dir: &Path, relative: &str, channels: usize, precision: Precision) -> Result<Self, StoreError> {
    let shape = [channels as u64];
    Ok(match precision {
      Precision::Single => Self::Single(NpyWriter::create(dir, relative, &shape)?),
      Precision::Double => Self::Double(NpyWriter::create(dir, relative, &shape)?),
    })
  }

  /// Appends `samples`; they are of the column's precision, as [`L2Writer::samples`] only admits those.
  fn write(&mut self, samples: &Samples) -> Result<(), StoreError> {
    match (self, samples) {
      (Self::Single(column), Samples::Single(data)) => column.write(data),
      (Self::Double(column), Samples::Double(data)) => column.write(data),
      _ => Err(StoreError::Npy {
        path: PathBuf::from("samples"),
        reason: "a sample matrix of the other precision".to_owned(),
      }),
    }
  }

  /// Finishes the column; returns its manifest entry.
  fn finish(self) -> Result<FileEntry, StoreError> {
    match self {
      Self::Single(column) => column.finish(),
      Self::Double(column) => column.finish(),
    }
  }
}

/// A sentence's EEG rows, kept while its neighbours' segments are placed.
struct Buffer {
  /// The sentence index.
  sentence: u32,
  /// Its first row in `samples/eeg.npy`.
  start: u64,
  /// Its samples, time-major (105 per row).
  data: Samples,
}

/// A segment of the current or previous sentence waiting for the next sentence's buffer.
struct Pending {
  /// The segment's row in the segment table.
  row: usize,
  /// Its samples, time-major (105 per row).
  data: Samples,
}

/// Writes one file's L2 artifact into a staging directory.
///
/// Segments of sentence `i` are placed once sentence `i + 1` has been read, because their bytes may sit in its
/// buffer (a block of `resultsZJS_NR.mat` does exactly that); memory holds three sentence buffers and two sentences'
/// segments.
///
/// # Examples
///
/// Driving the writer by hand, as [`write_l2`](super::write_l2) does, over a two-sentence file:
///
/// ```
/// # use the_ingest::mat::testing::{WriteOptions, write_mat};
/// # use the_ingest::mat::{Char, Struct, Value};
/// # let sentences = Value::Struct(Struct {
/// #   dims: [1, 2].into(),
/// #   fields: vec!["content".to_owned()],
/// #   values: vec![Value::Char(Char::from_text("One.")), Value::Char(Char::from_text("Two."))],
/// # });
/// # let bytes = write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?;
/// # let work = tempfile::tempdir()?;
/// use the_data::zuco1::{L2Writer, Precision};
/// use the_ingest::mat::MatFile;
///
/// let mut file = MatFile::buffered(std::io::Cursor::new(bytes))?;
/// let variable = file.find("sentenceData")?.ok_or("no sentenceData")?;
/// let dims = variable.header().dims.clone();
/// let mut reader = variable.into_struct_array()?;
/// let mut writer = L2Writer::create(work.path(), "sentenceData", &dims, reader.fields(), Precision::Single)?;
/// while let Some(sentence) = reader.next_element()? {
///   writer.push(sentence)?;
/// }
/// assert_eq!(writer.sentences(), 2);
///
/// let (_entries, report) = writer.finish()?;
/// assert_eq!((report.sentences, report.sentences_with_raw), (2, 0));
/// assert!(work.path().join("report.json").is_file());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct L2Writer {
  /// The staging directory.
  dir: PathBuf,
  /// Path patterns, classes, dims and counts of every value seen.
  census: Census,
  /// The root variable's path id.
  root: u32,
  /// Path ids of the root struct's fields, in field order.
  root_fields: Vec<u32>,
  /// What each path id means to the sample layout, filled as paths appear.
  special: Vec<Special>,
  /// The class of the sample matrices; a matrix of another class is a generic value.
  precision: Precision,
  /// `samples/eeg.npy`.
  eeg: Column,
  /// Rows written to `eeg`.
  eeg_rows: u64,
  /// `samples/eeg_own.npy`.
  own: Column,
  /// Rows written to `own`.
  own_rows: u64,
  /// `samples/eeg_prefix.npy`.
  prefix: Column,
  /// Rows written to `prefix`.
  prefix_rows: u64,
  /// `samples/et.npy`.
  et: Column,
  /// Rows written to `et`.
  et_rows: u64,
  /// The bulk and small frames of value blocks, by [`Frame`] code.
  frames: [FrameWriter; 2],
  /// Rows of `fields/blocks.npy`, by block id.
  blocks: Vec<[u64; block::WIDTH]>,
  /// Values stored as blocks, before dedup.
  block_values: u64,
  /// Their bytes, before dedup.
  block_bytes: u64,
  /// Rows of the fields index.
  nodes: Vec<[u32; node::WIDTH]>,
  /// Rows of the kinds table.
  kinds: Vec<[u8; kind::WIDTH]>,
  /// Every value's dims, concatenated.
  dims: Vec<u32>,
  /// Rows of the sentence table.
  sentences: Vec<[u64; sentence::WIDTH]>,
  /// Rows of the segment table.
  segments: Vec<[i64; segment::WIDTH]>,
  /// The current sentence's segment rows by (word, cell).
  slots: HashMap<(u32, u32), usize>,
  /// Sentence `i - 2`'s buffer while sentence `i` is pushed: sentence `i - 1`'s previous.
  older: Option<Buffer>,
  /// Sentence `i - 1`'s buffer while sentence `i` is pushed.
  previous: Option<Buffer>,
  /// Sentence `i`'s buffer, once its `rawData` is read.
  current: Option<Buffer>,
  /// Sentence `i - 1`'s segments, placed once sentence `i` is read.
  waiting: Vec<Pending>,
  /// Sentence `i`'s segments, read so far.
  pending: Vec<Pending>,
  /// Rows of every `105 x T` single EEG segment, before placement.
  segment_rows: u64,
  /// Sentences with a segment in a neighbour's buffer, by alignment.
  shifted: BTreeMap<i64, Vec<u64>>,
}

impl L2Writer {
  /// Starts an artifact in `dir` for the struct array `name` with dims `dims` and fields `fields`.
  ///
  /// # Arguments
  ///
  /// * `dir` - the directory to write into (a store producer's staging directory); created if missing.
  /// * `name` - the root variable's name (`sentenceData`), the root of every path pattern.
  /// * `dims` - the root struct array's dims, as its header gives them (`1 x N`).
  /// * `fields` - the root struct's field names, in file order: [`push`](Self::push) takes each element's values in
  ///   this order.
  /// * `precision` - the class of the file's sample matrices (`single` in ZuCo 1.0, `double` in ZuCo 2.0), and so of
  ///   its sample columns.
  ///
  /// # Errors
  ///
  /// [`IngestError::Store`] if a streamed column or the value blob cannot be created in `dir`.
  pub fn create(
    dir: &Path,
    name: &str,
    dims: &Dims,
    fields: &[String],
    precision: Precision,
  ) -> Result<Self, IngestError> {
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
      precision,
      eeg: Column::create(dir, layout::EEG, EEG_CHANNELS, precision)?,
      eeg_rows: 0,
      own: Column::create(dir, layout::EEG_OWN, EEG_CHANNELS, precision)?,
      own_rows: 0,
      prefix: Column::create(dir, layout::EEG_PREFIX, EEG_CHANNELS, precision)?,
      prefix_rows: 0,
      et: Column::create(dir, layout::ET, ET_CHANNELS, precision)?,
      et_rows: 0,
      frames: [
        FrameWriter::create(dir, Frame::Bulk)?,
        FrameWriter::create(dir, Frame::Small)?,
      ],
      blocks: Vec::new(),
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
    kinds[kind::CLASS] = the_adapter::mat::ArrayClass::Struct.code();
    writer.nodes.push(row);
    writer.kinds.push(kinds);

    Ok(writer)
  }

  /// Sentences pushed so far: the next sentence's index.
  #[must_use]
  pub fn sentences(&self) -> usize {
    self.sentences.len()
  }

  /// Writes one sentence (one element of the root struct array) and places the previous sentence's segments, now
  /// that the buffers on both sides of it are known.
  ///
  /// # Arguments
  ///
  /// * `element` - the next element of the root struct array, its values in the field order given to
  ///   [`create`](Self::create).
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
    let [bulk, small] = self.frames;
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
      self.prefix.finish()?,
      self.et.finish()?,
      bulk.blob.finish()?,
      small.blob.finish()?,
    ]);

    Ok((entries, report))
  }

  /// What path id `path` means to the sample layout, classifying every path up to it on first use.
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

  /// Appends `dims` (`None` for a zero-byte `[]`) to the dims column; returns its start and length.
  fn push_dims(&mut self, dims: Option<&Dims>) -> (u32, u32) {
    let start = dense(self.dims.len());
    let Some(dims) = dims else { return (start, 0) };
    self.dims.extend_from_slice(dims);

    (start, dense(dims.len()))
  }

  /// Writes `value` (and, for a container, everything inside it) as rows of the fields index; returns its row.
  ///
  /// # Arguments
  ///
  /// * `value` - the value to write, consumed: sample matrices move into the sample files without a copy.
  /// * `path` - its path id in the census.
  /// * `parent` - the fields-index row of the struct or cell holding it.
  /// * `sentence` - the sentence (root element) it belongs to.
  /// * `element` - its position in its parent: the struct element index, or the cell index.
  /// * `owner` - the struct element that owns it: for a cell item, the cell's own element (for `rawEEG{}`, the word),
  ///   which keys its fixation slot together with `element`.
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
    kinds[kind::CLASS] = value.class().map_or(0, the_adapter::mat::ArrayClass::code);
    let numel = value.numel();
    let frame = Frame::of(matches!(value, Value::Char(_)), numel);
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
                row[node::AUX] = self.block(imag.as_bytes(), frame)?;
              }
              (Source::Block, self.block(numeric.real.as_bytes(), frame)?)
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
          row[node::REF] = self.block(&bytes, frame)?;
          kinds[kind::SOURCE] = Source::Block as u8;
        }
        self.leaf(row, kinds);
      }
      Value::Char(text) => {
        kinds[kind::STORAGE] = storage_code(text.storage);
        if numel > 0 {
          row[node::REF] = self.block(bytemuck::cast_slice(&text.units), frame)?;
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

  /// Appends one value's fields-index `row` and its `kinds` row.
  fn leaf(&mut self, row: [u32; node::WIDTH], kinds: [u8; kind::WIDTH]) {
    self.nodes.push(row);
    self.kinds.push(kinds);
  }

  /// Writes a non-empty numeric array to a sample file if its pattern and shape say it belongs there; otherwise
  /// hands it back for a value block.
  ///
  /// A sentence's `rawData` goes to `samples/eeg.npy` at once; a fixation's EEG waits in `pending` to be placed; its
  /// eye tracking goes to `samples/et.npy` at once. `sentence`, `owner` and `cell` key the fixation slot (sentence,
  /// word, cell index); `id` is the value's fields-index row.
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
    let data = match (numeric.real, self.precision) {
      (Data::F32(data), Precision::Single) if shaped => Samples::Single(data),
      (Data::F64(data), Precision::Double) if shaped => Samples::Double(data),
      (real, _) => return Ok(Err(Numeric { real, ..numeric })),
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

  /// Records a segment slot whose value is not a sample matrix (a NaN placeholder, say), as kind `other` with its
  /// fields-index row `id`; the slot is keyed by (`sentence`, `owner`, `cell`) as in [`samples`](Self::samples).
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

  /// The segment row of (`word`, `cell`) in the current sentence (`sentence`), created on first use with every
  /// column absent.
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

  /// Places sentence `index`'s `waiting` segments: its own buffer is `previous`, the next is `current`, the one before
  /// `older`.
  fn place_all(&mut self, waiting: Vec<Pending>, index: u32) -> Result<(), IngestError> {
    if waiting.is_empty() {
      return Ok(());
    }

    let (own, next, before) = (self.previous.take(), self.current.take(), self.older.take());
    let result = self.place_with(waiting, index, [own.as_ref(), next.as_ref(), before.as_ref()]);
    (self.previous, self.current, self.older) = (own, next, before);

    result
  }

  /// Places the `waiting` segments of sentence `index` in `buffers` (own, next, previous, each ignored unless it
  /// really is that sentence's), writing what no buffer holds: an own segment to `eeg_own`, a prefix slice whole to
  /// `eeg_prefix`.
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
    let single: Vec<Option<&[f32]>> = buffers
      .iter()
      .map(|b| {
        b.and_then(|b| {
          if let Samples::Single(v) = &b.data {
            Some(v.as_slice())
          } else {
            None
          }
        })
      })
      .collect();
    let double: Vec<Option<&[f64]>> = buffers
      .iter()
      .map(|b| {
        b.and_then(|b| {
          if let Samples::Double(v) = &b.data {
            Some(v.as_slice())
          } else {
            None
          }
        })
      })
      .collect();

    for Pending { row, data } in waiting {
      let rows = data.len() / EEG_CHANNELS;
      let placement = match &data {
        Samples::Single(segment) => place(segment, &single, EEG_CHANNELS),
        Samples::Double(segment) => place(segment, &double, EEG_CHANNELS),
      };
      let (found, start, rows_in) = match placement {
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

      // A slice stores nothing; an own segment goes to `eeg_own`, a prefix slice whole (head included) to `eeg_prefix`.
      if rows_in < rows {
        entry[segment::OWN_ROWS] = signed((rows - rows_in) as u64);
        if rows_in == 0 {
          entry[segment::OWN_START] = signed(self.own_rows);
          self.own.write(&data)?;
          self.own_rows += rows as u64;
        } else {
          entry[segment::PREFIX_START] = signed(self.prefix_rows);
          self.prefix.write(&data)?;
          self.prefix_rows += rows as u64;
        }
      }
    }

    Ok(())
  }

  /// Stores `bytes` as a block of `frame`, once per frame: identical bytes (by BLAKE3) in the same frame share one
  /// block. Returns the block id.
  fn block(&mut self, bytes: &[u8], frame: Frame) -> Result<u32, IngestError> {
    self.block_values += 1;
    self.block_bytes += bytes.len() as u64;
    let hash = *blake3::hash(bytes).as_bytes();
    let writer = &mut self.frames[frame as usize];
    if let Some(&id) = writer.ids.get(&hash) {
      return Ok(id);
    }

    let id = dense(self.blocks.len());
    writer
      .blob
      .write_all(bytes)
      .map_err(|source| IngestError::io(self.dir.join(frame.path()), source))?;
    let mut row = [0; block::WIDTH];
    row[block::OFFSET] = writer.len;
    row[block::BYTES] = bytes.len() as u64;
    row[block::FRAME] = frame as u64;
    self.blocks.push(row);
    writer.len += bytes.len() as u64;
    writer.ids.insert(hash, id);

    Ok(id)
  }

  /// The file's `report.json`, from the counts gathered while writing.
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
        eeg_prefix_rows: self.prefix_rows,
        et_rows: self.et_rows,
        segment_rows: self.segment_rows,
      },
      segments,
      blocks: BlockCounts {
        values: self.block_values,
        bytes: self.block_bytes,
        unique: self.blocks.len() as u64,
        unique_bytes: self.frames.iter().map(|f| f.len).sum(),
        small_unique_bytes: self.frames[Frame::Small as usize].len,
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

  /// The file's `schema.json`.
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
        blocks: &block::NAMES,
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
        frame: Frame::ALL.map(Frame::path),
        et_kind: EtKind::ALL.map(EtKind::name),
        alignment_none: ALIGNMENT_NONE,
        none: NONE,
        no_ref: NO_REF,
        flags: [("logical", kind::LOGICAL), ("complex", kind::COMPLEX)],
      },
    }
  }
}

/// One zstd frame of value blocks being written, with its dedup map.
struct FrameWriter {
  /// The frame's compressed stream.
  blob: BlobWriter,
  /// Decompressed bytes written so far: the next block's offset.
  len: u64,
  /// Block id by the BLAKE3 hash of its bytes.
  ids: HashMap<[u8; 32], u32>,
}

impl FrameWriter {
  /// Starts `frame`'s file in `dir`, empty.
  fn create(dir: &Path, frame: Frame) -> Result<Self, StoreError> {
    Ok(Self {
      blob: BlobWriter::create(dir, frame.path())?,
      len: 0,
      ids: HashMap::new(),
    })
  }
}

/// `fields/schema.json`.
#[derive(Serialize)]
struct Schema<'a> {
  /// [`LAYOUT_VERSION`].
  layout: u32,
  /// The root variable.
  variable: &'a str,
  /// Every path pattern, by id.
  paths: Vec<SchemaPath<'a>>,
  /// Every struct field set, by id.
  field_sets: &'a [Vec<String>],
  /// Struct elements per (path, field set).
  struct_elements: Vec<StructElements>,
  /// Column names of every table.
  columns: Columns,
  /// What the small codes in the tables mean.
  codes: Codes,
}

#[derive(Serialize)]
/// One path pattern of `schema.json`.
struct SchemaPath<'a> {
  /// The path id the fields index uses.
  id: usize,
  /// The pattern, such as `sentenceData.word.content`.
  pattern: &'a str,
  /// Values per MATLAB class.
  classes: &'a BTreeMap<String, u64>,
  /// Each dimension's range, by position.
  dims: &'a BTreeMap<usize, the_adapter::mat::DimsRange>,
}

#[derive(Serialize)]
/// How many elements the structs of one path and field set hold.
struct StructElements {
  /// The path id.
  path: u32,
  /// The field set id.
  field_set: u32,
  /// Struct elements, summed over values.
  elements: u64,
}

#[derive(Serialize)]
/// Column names of every table, as `schema.json` repeats them.
struct Columns {
  /// [`sentence::NAMES`].
  sentences: &'static [&'static str],
  /// [`segment::NAMES`].
  segments: &'static [&'static str],
  /// [`node::NAMES`].
  fields_index: &'static [&'static str],
  /// [`kind::NAMES`].
  fields_kinds: &'static [&'static str],
  /// [`block::NAMES`].
  blocks: &'static [&'static str],
}

#[derive(Serialize)]
/// What the codes stored in the tables mean, as `schema.json` lists them.
struct Codes {
  /// [`Source`] names, by code.
  source: [&'static str; 5],
  /// [`SegmentKind`] names, by code.
  segment_kind: [&'static str; 5],
  /// [`Frame`] files, by code.
  frame: [&'static str; 2],
  /// [`EtKind`] names, by code.
  et_kind: [&'static str; 3],
  /// [`ALIGNMENT_NONE`].
  alignment_none: i64,
  /// [`NONE`].
  none: i64,
  /// [`NO_REF`].
  no_ref: u32,
  /// The kind-row flag bits, by name.
  flags: [(&'static str, u8); 2],
}

/// An alignment as the report names it: `none`, `+1`, `0` or `-1`.
fn alignment_name(alignment: i64) -> String {
  match alignment {
    ALIGNMENT_NONE => "none".to_owned(),
    a if a > 0 => format!("+{a}"),
    a => a.to_string(),
  }
}

/// A MAT storage type's code, as one byte.
fn storage_code(storage: the_adapter::mat::DataType) -> u8 {
  u8::try_from(storage.code()).unwrap_or(u8::MAX)
}

// Rows, offsets and ids of one file stay far below 2^31; saturating keeps a broken file from wrapping silently.
/// A row, id or count of one file as a `u32` column value, saturating.
fn dense(len: usize) -> u32 {
  u32::try_from(len).unwrap_or(u32::MAX)
}

/// A row or count as an `i64` segment-table value, saturating.
fn signed(value: u64) -> i64 {
  i64::try_from(value).unwrap_or(i64::MAX)
}

/// Writes `rows` as an `(n, W)` NPY table at `relative` in `dir`.
fn table<T: the_store::NpyDtype, const W: usize>(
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

/// Writes `value` as pretty JSON with a trailing newline.
fn write_json(path: &Path, value: &impl Serialize) -> Result<(), IngestError> {
  let mut text = serde_json::to_vec_pretty(value).map_err(|source| IngestError::Json {
    path: path.to_path_buf(),
    source,
  })?;
  text.push(b'\n');
  fs::write(path, text).map_err(|source| IngestError::io(path, source))
}
