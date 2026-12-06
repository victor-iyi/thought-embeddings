//! Streams one `results*.mat` file's sentences into the L2 layout, one sentence at a time.
//!
//! [`L2Writer`] takes the root struct array's elements as a MAT reader yields them. It streams every append-only
//! table to disk as it grows, so a file of several GB is parsed with a few sentences in memory:
//!
//! - three sentence buffers;
//! - two sentences' fixation segments;
//! - the sentence being written;
//! - on a pool of two or more threads, the next sentence, which the reader decodes meanwhile
//!   ([`the_adapter::ahead`](the_adapter::ahead())).
//!
//! Each corpus's format reader ([`crate::zuco1::write_l2`], [`crate::zuco2::write_l2`]) drives the writer for a whole
//! file through the same loop. [`L2Writer`]'s own example drives it by hand.
//!
//! # Examples
//!
//! A one-sentence file whose `rawData` is `105 x 3`, written to L2: the report counts its sentence and EEG rows.
//!
//! ```
//! use the_data::zuco::testing::{one_sentence, results_file};
//! use the_data::zuco1::ZUCO1;
//!
//! let work = tempfile::tempdir()?;
//! let source = work.path().join("resultsZAB_NR.mat");
//! std::fs::write(&source, results_file(&ZUCO1, &one_sentence("One.", 3))?)?;
//!
//! let report = ZUCO1.parse_file(&source, &work.path().join("l2"))?;
//! assert_eq!((report.sentences, report.sentences_with_raw), (1, 1));
//! assert_eq!(report.samples.eeg_rows, 3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod blocks;
mod emit;
mod rows;
mod samples;
mod schema;
#[cfg(test)]
mod tests;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use the_adapter::mat::{Census, Dims, StructElement};
use the_adapter::samples::Precision;
use the_adapter::{IngestError, Job, ahead};
use the_store::{Cancel, FileEntry};

use blocks::FrameWriter;
use emit::Special;
use rows::{Rows, table};
use samples::{Buffer, Column, Pending};
use schema::write_json;

use super::dense;
use super::layout::{self, EEG_CHANNELS, ET_CHANNELS, Frame, NO_REF, VARIABLE, block, kind, node, segment, sentence};
use super::report::FileReport;

/// What a finished parse hands back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Written {
  /// The manifest entry of every file of the artifact, each hashed while it was written, so the store hashes none of
  /// them again.
  pub entries: Vec<FileEntry>,
  /// The counts gathered while writing, as `report.json` holds them.
  pub report: FileReport,
}

/// Writes one file's L2 artifact into a staging directory.
///
/// Segments of sentence `i` are placed once sentence `i + 1` has been read, because their bytes may sit in its
/// buffer (a block of `resultsZJS_NR.mat` does exactly that). The writer therefore holds three sentence buffers and
/// two sentences' segments, beside the sentence [`push`](Self::push) is writing.
///
/// # Examples
///
/// Driving the writer by hand, as [`zuco1::write_l2`](crate::zuco1::write_l2) does, over a two-sentence file:
///
/// ```
/// use the_adapter::mat::MatFile;
/// use the_adapter::samples::Precision;
/// use the_data::zuco::L2Writer;
/// use the_data::zuco::testing::{results_file, structure, text};
/// use the_data::zuco1::ZUCO1;
///
/// let work = tempfile::tempdir()?;
/// let sentences = structure(&["content"], vec![vec![text("One.")], vec![text("Two.")]]);
/// let bytes = results_file(&ZUCO1, &sentences)?;
///
/// let mut file = MatFile::buffered(std::io::Cursor::new(bytes))?;
/// let variable = file.find("sentenceData")?.ok_or("no sentenceData")?;
/// let dims = variable.header().dims.clone();
/// let mut reader = variable.into_struct_array()?;
/// let mut writer = L2Writer::create(work.path(), "sentenceData", &dims, reader.fields(), Precision::Single)?;
///
/// while let Some(sentence) = reader.next_element()? {
///   writer.push(sentence)?;
/// }
///
/// assert_eq!(writer.sentences(), 2);
///
/// let written = writer.finish()?;
/// assert_eq!((written.report.sentences, written.report.sentences_with_raw), (2, 0));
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
  /// `fields/blocks.npy`, one row per block id.
  blocks: Rows<u64, { block::WIDTH }>,
  /// Values stored as blocks, before dedup.
  block_values: u64,
  /// Their bytes, before dedup.
  block_bytes: u64,
  /// `fields/fields_index.npy`, one row per value.
  nodes: Rows<u32, { node::WIDTH }>,
  /// `fields/fields_kinds.npy`, row for row with `nodes`.
  kinds: Rows<u8, { kind::WIDTH }>,
  /// `fields/dims.npy`: every value's dims, concatenated.
  dims: Rows<u32, 1>,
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
  /// `dir` is created if missing; a store producer passes its staging directory. `name` is the root variable's name
  /// (`sentenceData`), the root of every path pattern. `dims` are the root struct array's, as its header gives them
  /// (`1 x N`). `fields` are its field names in file order: [`push`](Self::push) takes each element's values in this
  /// order. `precision` is the class of the file's sample matrices (`single` in ZuCo 1.0, `double` in ZuCo 2.0), and
  /// so of the artifact's sample columns.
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
      blocks: Rows::create(dir, layout::FIELDS_BLOCKS)?,
      block_values: 0,
      block_bytes: 0,
      nodes: Rows::create(dir, layout::FIELDS_INDEX)?,
      kinds: Rows::create(dir, layout::FIELDS_KINDS)?,
      dims: Rows::create(dir, layout::FIELDS_DIMS)?,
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

    let (dims_start, ndims) = writer.push_dims(Some(dims))?;
    let mut row = [NO_REF; node::WIDTH];
    row[node::PATH] = root;
    row[node::DIMS_START] = dims_start;
    row[node::NDIMS] = ndims;
    row[node::AUX] = set;

    let mut kinds = [0; kind::WIDTH];
    kinds[kind::CLASS] = the_adapter::mat::ArrayClass::Struct.code();
    writer.leaf(row, kinds)?;

    Ok(writer)
  }

  /// Sentences pushed so far: the next sentence's index.
  #[must_use]
  pub fn sentences(&self) -> usize {
    self.sentences.len()
  }

  /// Writes one sentence and places the previous sentence's segments, now that the buffers on both sides of it are
  /// known.
  ///
  /// `element` is the next element of the root struct array. Its values are in the field order given to
  /// [`create`](Self::create).
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the element has more or fewer values than the root struct array has fields (nothing is
  /// written), [`IngestError::Store`] or [`IngestError::Io`] if writing a column or the value blob fails.
  pub fn push(&mut self, element: StructElement) -> Result<(), IngestError> {
    let index = dense(self.sentences.len());

    if element.values().len() != self.root_fields.len() {
      return Err(IngestError::Layout {
        dir: self.dir.clone(),
        reason: format!(
          "sentence {index} has {} values, but the root struct array has {} fields",
          element.values().len(),
          self.root_fields.len()
        ),
      });
    }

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

    // The window moves on by one sentence.
    self.older = self.previous.take();
    self.previous = self.current.take();
    self.waiting = std::mem::take(&mut self.pending);

    Ok(())
  }

  /// Places the last sentence's segments, writes the tables, schema and report, and returns every file's entry with
  /// the report.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] or [`IngestError::Json`] if the schema or report cannot be written, and
  /// [`IngestError::Store`] if a table or streamed column cannot be finished.
  pub fn finish(mut self) -> Result<Written, IngestError> {
    // Between pushes `previous` holds the last sentence's buffer and `older` the one before; there is no next.
    let last = dense(self.sentences.len()).wrapping_sub(1);
    let (own, before) = (self.previous.take(), self.older.take());
    let waiting = std::mem::take(&mut self.waiting);
    self.place_with(waiting, last, [own.as_ref(), None, before.as_ref()])?;
    self.census.finish();

    let dir = self.dir.clone();
    let report = self.report();

    let mut entries = vec![
      write_json(&dir, layout::SCHEMA, &self.schema())?,
      write_json(&dir, layout::REPORT, &report)?,
    ];

    let [bulk, small] = self.frames;

    entries.extend([
      table(&dir, layout::SENTENCES, &self.sentences)?,
      table(&dir, layout::SEGMENTS, &self.segments)?,
      self.nodes.finish()?,
      self.kinds.finish()?,
      self.blocks.finish()?,
      self.dims.finish()?,
      self.eeg.finish()?,
      self.own.finish()?,
      self.prefix.finish()?,
      self.et.finish()?,
      bulk.blob.finish()?,
      small.blob.finish()?,
    ]);

    Ok(Written { entries, report })
  }
}

/// Refuses a results file (at `path`) whose variables `names` include any besides [`VARIABLE`], which L2 would not
/// keep.
pub(crate) fn only_sentence_data<N: AsRef<str>>(
  path: &Path,
  names: impl IntoIterator<Item = N>,
) -> Result<(), IngestError> {
  let others: Vec<String> = names
    .into_iter()
    .filter(|name| name.as_ref() != VARIABLE)
    .map(|name| name.as_ref().to_owned())
    .collect();

  if others.is_empty() {
    return Ok(());
  }

  Err(IngestError::Unrecognised {
    path: path.to_path_buf(),
    reason: format!("holds variables besides {VARIABLE:?} that L2 would not keep: {others:?}"),
  })
}

/// The refusal of a results file (at `path`) without [`VARIABLE`].
pub(crate) fn no_sentence_data(path: &Path) -> IngestError {
  IngestError::Unrecognised {
    path: path.to_path_buf(),
    reason: format!("no variable {VARIABLE:?}"),
  }
}

// A job's progress callback is shared between threads, because a sentence may be written on another thread than the
// one that called the parse. A caller's `FnMut` is exclusive, so it sits behind a lock while the parse runs. Reports
// are made one at a time, once per sentence written, so no thread ever waits for that lock.
/// Runs `parse` with a job that polls `cancel` and hands every progress report to `progress`, in the order the
/// reports are made.
pub(crate) fn with_job<T>(
  cancel: &Cancel,
  progress: &mut (dyn FnMut(u64) + Send),
  parse: impl FnOnce(&Job<'_>) -> T,
) -> T {
  let progress = Mutex::new(progress);

  let report = |bytes: u64| {
    // A poisoned lock means the callback panicked: that panic is on its way up, and no later report matters.
    if let Ok(mut progress) = progress.lock() {
      progress(bytes);
    }
  };

  parse(&Job::new(cancel, &report))
}

// L2 is lossless for any `sentenceData`, an array of no sentences included: such a file parses to an artifact of no
// rows, in both formats. Whether a recording can be made of it is the lowering's question, not the parse's.
/// Streams every sentence of `sentences` into an L2 artifact in `dir`.
///
/// `sentences` yields the elements of the root struct array of a results file, each with the input bytes consumed
/// (or an estimate of them) once it was read. `fields` are the array's field names in file order, `dims` its dims,
/// and `precision` the class of the file's sample matrices.
///
/// Once per sentence, before it is written, `job` is polled; after it is written, `job` is told the input consumed
/// when that sentence was read. The next sentence is decoded meanwhile when the pool has a thread to spare
/// ([`ahead`]); the bytes written are the same either way.
///
/// # Errors
///
/// The first error of `sentences` or of the writer in sentence order, and [`IngestError::Cancelled`] if `job` is
/// cancelled.
pub(crate) fn write_sentences(
  fields: &[String],
  sentences: impl Iterator<Item = Result<(StructElement, u64), IngestError>> + Send,
  dims: &Dims,
  precision: Precision,
  dir: &Path,
  job: &Job<'_>,
) -> Result<Written, IngestError> {
  let mut writer = L2Writer::create(dir, VARIABLE, dims, fields, precision)?;

  ahead(sentences, |(element, consumed)| {
    job.check()?;
    writer.push(element)?;
    job.progress(consumed);

    Ok(())
  })?;

  writer.finish()
}

/// A row or count as an `i64` segment-table value, saturating.
fn signed(value: u64) -> i64 {
  i64::try_from(value).unwrap_or(i64::MAX)
}
