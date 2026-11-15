//! Reading one file's L2 artifact back: every table mapped, each frame of value blocks decompressed on first use.
//!
//! [`L2File`] is the only reader of the layout in [`layout`]: the digest and the IR lowering read L2 through it.
//! Opening maps the tables and checks their shapes and types once, so reading a table afterwards cannot fail. The
//! samples and value blocks are read only when asked for.
//!
//! # Examples
//!
//! A two-sentence file without EEG, parsed and opened: one sentence row each, and no sample rows.
//!
//! ```
//! use the_data::zuco::layout::sentence;
//! use the_data::zuco::testing::{parsed, structure, text};
//! use the_data::zuco1::ZUCO1;
//!
//! let work = tempfile::tempdir()?;
//! let sentences = structure(&["content"], vec![vec![text("One.")], vec![text("Two.")]]);
//! let l2 = parsed(&ZUCO1, &sentences, work.path())?;
//!
//! assert_eq!(l2.sentences().len(), 2);
//! assert!(l2.sentences().iter().all(|row| row[sentence::HAS_RAW] == 0 && row[sentence::ROWS] == 0));
//! assert!(l2.segments().is_empty(), "no word struct, so no fixation slots");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod blocks;
mod samples;
mod values;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;
use serde::de::DeserializeOwned;
use the_adapter::IngestError;
use the_adapter::samples::Precision;
use the_store::{Artifact, Dtype, FileEntry, Npy, NpyDtype, NpyTable};

use super::layout::{self, EEG_CHANNELS, ET_CHANNELS, block, kind, node, segment, sentence};
use super::report::FileReport;

/// One file's L2 artifact, opened for reading.
///
/// Tables and sample columns are memory-mapped and checked once, by [`open`](Self::open). Each zstd frame of value
/// blocks is decompressed the first time one of its blocks is read and kept for the life of the value, so a reader
/// of text and scalars (the IR lowering) never inflates the bulk frame.
///
/// # Examples
///
/// A one-sentence file (its text and a `105 x 2` `rawData` holding 0 to 209 in MATLAB's column-major order), parsed
/// and read back:
///
/// ```
/// use the_data::zuco::layout::{EEG_CHANNELS, Frame, sentence};
/// use the_data::zuco::testing::{one_sentence, parsed};
/// use the_data::zuco1::ZUCO1;
///
/// let work = tempfile::tempdir()?;
/// let l2 = parsed(&ZUCO1, &one_sentence("Hello there", 2), work.path())?;
///
/// let first_text = l2.nodes().iter().zip(l2.kinds()).find_map(|(row, &kinds)| l2.text(row, kinds).transpose());
/// assert_eq!(first_text.transpose()?.as_deref(), Some("Hello there"));
/// assert!(l2.is_inflated(Frame::Small) && !l2.is_inflated(Frame::Bulk), "text is in the small frame");
///
/// // The sentence's EEG, time-major: row 1 holds the second sample of every channel.
/// let [start, rows, _] = l2.sentences()[0];
/// assert_eq!(rows, 2);
/// let eeg = l2.eeg_bytes(start, rows)?;
/// assert_eq!(eeg.len(), 2 * EEG_CHANNELS * 4);
/// let second_row_first_channel = f32::from_le_bytes(eeg[EEG_CHANNELS * 4..][..4].try_into()?);
/// assert_eq!(second_row_first_channel, 105.0);
/// assert_eq!(sentence::NAMES[sentence::ROWS], "rows");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug)]
pub struct L2File {
  /// The artifact directory.
  dir: PathBuf,
  /// Path patterns by id, from `schema.json`.
  patterns: Vec<String>,
  /// [`layout::FIELDS_INDEX`].
  nodes: NpyTable<u32, { node::WIDTH }>,
  /// [`layout::FIELDS_KINDS`].
  kinds: NpyTable<u8, { kind::WIDTH }>,
  /// [`layout::FIELDS_DIMS`].
  dims: Npy,
  /// [`layout::FIELDS_BLOCKS`].
  blocks: NpyTable<u64, { block::WIDTH }>,
  /// Each [`Frame`](layout::Frame)'s decompressed bytes, by code, filled on first use.
  frames: [OnceLock<Vec<u8>>; 2],
  /// [`layout::SENTENCES`].
  sentences: NpyTable<u64, { sentence::WIDTH }>,
  /// [`layout::SEGMENTS`].
  segments: NpyTable<i64, { segment::WIDTH }>,
  /// [`layout::EEG`].
  eeg: Npy,
  /// [`layout::EEG_OWN`].
  eeg_own: Npy,
  /// [`layout::EEG_PREFIX`].
  eeg_prefix: Npy,
  /// [`layout::ET`].
  et: Npy,
  /// The class of the four sample columns, read from their dtypes when the artifact was opened.
  precision: Precision,
  /// The artifact's manifest entries when it was opened from the store ([`L2File::from_artifact`]), else empty.
  entries: Vec<FileEntry>,
}

// The digest shares one opened artifact between the threads that hash its patterns.
const _: () = {
  /// Compiles only for a type that threads may share.
  const fn shared<T: Sync>() {}

  shared::<L2File>();
};

/// The part of `schema.json` a reader needs: the path patterns.
#[derive(Deserialize)]
struct SchemaPatterns {
  /// Every path pattern, in id order.
  paths: Vec<PatternName>,
}

/// One entry of `schema.json`'s `paths`.
#[derive(Deserialize)]
struct PatternName {
  /// The pattern, such as `sentenceData.word.content`.
  pattern: String,
}

impl L2File {
  /// Opens the artifact in `dir`: reads `schema.json`, maps every table and checks each one's shape and type. No
  /// frame of value blocks is read yet.
  ///
  /// The checks run here, once, so [`nodes`](Self::nodes), [`kinds`](Self::kinds), [`sentences`](Self::sentences),
  /// [`segments`](Self::segments), [`dims`](Self::dims) and [`precision`](Self::precision) cannot fail afterwards.
  ///
  /// # Errors
  ///
  /// - [`IngestError::Io`] or [`IngestError::Json`] if `schema.json` cannot be read.
  /// - [`IngestError::Store`] if a table cannot be mapped.
  /// - [`IngestError::Layout`] if a table has another shape or element type than the layout gives it, if the fields
  ///   index and the kinds table differ in length, or if the sample columns are not all `f32` or all `f64`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::IngestError;
  /// use the_data::zuco::L2File;
  ///
  /// let empty = tempfile::tempdir()?;
  /// assert!(matches!(L2File::open(empty.path()), Err(IngestError::Io { .. })), "no schema.json");
  /// # Ok::<(), std::io::Error>(())
  /// ```
  pub fn open(dir: impl AsRef<Path>) -> Result<Self, IngestError> {
    let dir = dir.as_ref();
    let open = |relative: &str| Npy::open(dir.join(relative)).map_err(IngestError::from);
    let schema_path = dir.join(layout::SCHEMA);
    let text = fs::read(&schema_path).map_err(|source| IngestError::io(&schema_path, source))?;

    let schema: SchemaPatterns = serde_json::from_slice(&text).map_err(|source| IngestError::Json {
      path: schema_path,
      source,
    })?;

    let nodes = table::<u32, { node::WIDTH }>(dir, layout::FIELDS_INDEX)?;
    let kinds = table::<u8, { kind::WIDTH }>(dir, layout::FIELDS_KINDS)?;
    let dims = open(layout::FIELDS_DIMS)?;
    let blocks = table::<u64, { block::WIDTH }>(dir, layout::FIELDS_BLOCKS)?;
    let sentences = table::<u64, { sentence::WIDTH }>(dir, layout::SENTENCES)?;
    let segments = table::<i64, { segment::WIDTH }>(dir, layout::SEGMENTS)?;

    if dims.shape().len() != 1 || dims.as_slice::<u32>().is_err() {
      return Err(layout_error(
        dir,
        format!(
          "{} is {:?} of shape {:?}, expected (n,) of uint32",
          layout::FIELDS_DIMS,
          dims.dtype(),
          dims.shape()
        ),
      ));
    }

    if nodes.len() != kinds.len() {
      return Err(layout_error(
        dir,
        format!("{} index rows but {} kind rows", nodes.len(), kinds.len()),
      ));
    }

    let eeg = open(layout::EEG)?;
    let eeg_own = open(layout::EEG_OWN)?;
    let eeg_prefix = open(layout::EEG_PREFIX)?;
    let et = open(layout::ET)?;
    let precision = check_samples(dir, &eeg, EEG_CHANNELS, layout::EEG)?;

    for (npy, channels, name) in [
      (&eeg_own, EEG_CHANNELS, layout::EEG_OWN),
      (&eeg_prefix, EEG_CHANNELS, layout::EEG_PREFIX),
      (&et, ET_CHANNELS, layout::ET),
    ] {
      if check_samples(dir, npy, channels, name)? != precision {
        return Err(layout_error(
          dir,
          format!("{name} is not of {}'s precision", layout::EEG),
        ));
      }
    }

    Ok(Self {
      dir: dir.to_path_buf(),
      patterns: schema.paths.into_iter().map(|p| p.pattern).collect(),
      nodes,
      kinds,
      dims,
      blocks,
      frames: [OnceLock::new(), OnceLock::new()],
      sentences,
      segments,
      eeg,
      eeg_own,
      eeg_prefix,
      et,
      precision,
      entries: Vec::new(),
    })
  }

  /// Opens an artifact the store holds, as [`open`](Self::open) does, and keeps its manifest entries.
  ///
  /// A reader that adopts one of its sample columns then reuses the column's hash ([`entry`](Self::entry)) instead of
  /// hashing it again.
  ///
  /// # Errors
  ///
  /// As [`open`](Self::open).
  pub fn from_artifact(artifact: &Artifact) -> Result<Self, IngestError> {
    let mut l2 = Self::open(&artifact.dir)?;
    l2.entries.clone_from(&artifact.manifest.files);

    Ok(l2)
  }

  /// The manifest entry of the artifact's file `relative` (a [`layout`] file name such as [`layout::EEG`]), or
  /// `None` for a file the manifest lacks or an artifact opened by path ([`open`](Self::open)).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco::layout;
  /// use the_data::zuco::testing::{one_sentence, parsed};
  /// use the_data::zuco1::ZUCO1;
  ///
  /// let work = tempfile::tempdir()?;
  /// let l2 = parsed(&ZUCO1, &one_sentence("Hi", 2), work.path())?;
  /// assert!(l2.entry(layout::EEG).is_none(), "opened by path: no manifest to read a hash from");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  #[must_use]
  pub fn entry(&self, relative: &str) -> Option<&FileEntry> {
    self.entries.iter().find(|entry| entry.path == relative)
  }

  /// Reads `report.json` from an artifact directory, without opening the rest of the artifact.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if `report.json` cannot be read, [`IngestError::Json`] if it does not parse.
  pub fn report(dir: impl AsRef<Path>) -> Result<FileReport, IngestError> {
    read_report(dir.as_ref())
  }

  /// The artifact directory.
  #[must_use]
  pub fn dir(&self) -> &Path {
    &self.dir
  }

  /// Path patterns (`sentenceData.word.content`), by id: index this with a fields-index row's [`node::PATH`].
  #[must_use]
  pub fn patterns(&self) -> &[String] {
    &self.patterns
  }

  /// Fields index rows, one per value in file (depth-first) order; columns as in [`node`].
  #[must_use]
  pub fn nodes(&self) -> &[[u32; node::WIDTH]] {
    self.nodes.rows()
  }

  /// Kind rows, one per value, row for row with [`L2File::nodes`] (same length); columns as in [`kind`].
  #[must_use]
  pub fn kinds(&self) -> &[[u8; kind::WIDTH]] {
    self.kinds.rows()
  }

  /// Sentence rows, one per sentence; columns as in [`sentence`].
  #[must_use]
  pub fn sentences(&self) -> &[[u64; sentence::WIDTH]] {
    self.sentences.rows()
  }

  /// Segment rows, one per fixation slot; columns as in [`segment`].
  #[must_use]
  pub fn segments(&self) -> &[[i64; segment::WIDTH]] {
    self.segments.rows()
  }

  /// The concatenated dims of every value; a value's are at its [`node::DIMS_START`] for [`node::NDIMS`] entries.
  #[must_use]
  pub fn dims(&self) -> &[u32] {
    self.dims.as_slice().unwrap_or(&[])
  }

  /// The dims of a fields-index row (a row of [`L2File::nodes`]): empty for a zero-byte `[]`.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the row's range lies outside the dims column.
  pub fn dims_of(&self, row: &[u32; node::WIDTH]) -> Result<&[u32], IngestError> {
    let start = row[node::DIMS_START] as usize;

    self
      .dims()
      .get(start..start.saturating_add(row[node::NDIMS] as usize))
      .ok_or_else(|| self.layout(format!("dims {start}+{} out of range", row[node::NDIMS])))
  }

  /// The class of the file's sample columns: `single` (`f32`) for ZuCo 1.0, `double` (`f64`) for ZuCo 2.0.
  #[must_use]
  pub fn precision(&self) -> Precision {
    self.precision
  }

  /// Rows of the blocks table, one per unique value block; columns as in [`block`].
  fn blocks(&self) -> &[[u64; block::WIDTH]] {
    self.blocks.rows()
  }

  /// A [`IngestError::Layout`] naming this artifact and `reason`.
  pub(crate) fn layout(&self, reason: String) -> IngestError {
    layout_error(&self.dir, reason)
  }
}

/// Reads `report.json` of the artifact in `dir` as `T`: the whole [`FileReport`], or any part of its fields.
pub(crate) fn read_report<T: DeserializeOwned>(dir: &Path) -> Result<T, IngestError> {
  let path = dir.join(layout::REPORT);
  let text = fs::read(&path).map_err(|source| IngestError::io(&path, source))?;

  serde_json::from_slice(&text).map_err(|source| IngestError::Json { path, source })
}

/// A [`IngestError::Layout`] naming the artifact in `dir` and `reason`.
fn layout_error(dir: &Path, reason: String) -> IngestError {
  IngestError::Layout {
    dir: dir.to_path_buf(),
    reason,
  }
}

// The shape and the element type are checked here, once: the table then hands out its rows without a `Result`.
/// Maps file `name` of the artifact in `dir` as an `(n, W)` table of `T`.
///
/// # Errors
///
/// [`IngestError::Store`] if the file cannot be mapped, and [`IngestError::Layout`] if it has another shape or
/// element type.
fn table<T: NpyDtype, const W: usize>(dir: &Path, name: &str) -> Result<NpyTable<T, W>, IngestError> {
  let npy = Npy::open(dir.join(name))?;

  // The store's row view also takes a one-dimensional array as rows of one value; an L2 table is always `(n, W)`.
  if npy.shape().len() != 2 || npy.shape()[1] != W as u64 {
    return Err(layout_error(
      dir,
      format!("{name} has shape {:?}, expected (n, {W})", npy.shape()),
    ));
  }

  npy
    .into_table()
    .map_err(|error| layout_error(dir, format!("{name}: {error}")))
}

/// Checks that `npy` (file `name` of the artifact in `dir`) is a `(rows, channels)` column of `f32` or `f64`;
/// returns which.
fn check_samples(dir: &Path, npy: &Npy, channels: usize, name: &str) -> Result<Precision, IngestError> {
  let precision = match npy.dtype() {
    Dtype::F32 => Precision::Single,
    Dtype::F64 => Precision::Double,
    other => return Err(layout_error(dir, format!("{name} has dtype {other:?}, not f32 or f64"))),
  };

  if npy.shape().len() != 2 || npy.shape()[1] != channels as u64 {
    return Err(layout_error(
      dir,
      format!("{name} has shape {:?}, expected (n, {channels})", npy.shape()),
    ));
  }

  Ok(precision)
}

// Offsets inside one artifact, which is mapped into memory, always fit the address space.
/// `value` as a `usize`, saturating.
fn to_usize(value: u64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}
