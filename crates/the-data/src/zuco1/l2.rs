//! Reading one file's L2 artifact back: every table mapped, each frame of value blocks decompressed on first use.
//!
//! [`L2File`] is the only reader of the layout in [`layout`]: the digest and the IR lowering read L2 through it.
//! Opening maps the tables and checks their shapes; the samples and value blocks are read only when asked for.
//!
//! # Examples
//!
//! A two-sentence file without EEG, parsed and opened: one sentence row each, and no sample rows.
//!
//! ```
//! # use the_ingest::mat::testing::{WriteOptions, write_mat};
//! # use the_ingest::mat::{Char, Struct, Value};
//! # let sentences = Value::Struct(Struct {
//! #   dims: [1, 2].into(),
//! #   fields: vec!["content".to_owned()],
//! #   values: vec![Value::Char(Char::from_text("One.")), Value::Char(Char::from_text("Two."))],
//! # });
//! # let bytes = write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?;
//! # let work = tempfile::tempdir()?;
//! # let dir = work.path().join("l2");
//! # the_data::zuco1::write_l2(std::io::Cursor::new(bytes), "resultsZAB_NR.mat".as_ref(), &dir, &the_store::Cancel::new(), &mut |_| {})?;
//! use the_data::zuco1::L2File;
//! use the_data::zuco1::layout::sentence;
//!
//! let l2 = L2File::open(&dir)?;
//! assert_eq!(l2.sentences()?.len(), 2);
//! assert!(l2.sentences()?.iter().all(|row| row[sentence::HAS_RAW] == 0 && row[sentence::ROWS] == 0));
//! assert!(l2.segments()?.is_empty(), "no word struct, so no fixation slots");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::borrow::Cow;
use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::Deserialize;
use the_store::{Blob, Dtype, Npy, NpyDtype};

use super::layout::{
  self, EEG_CHANNELS, ET_CHANNELS, EtKind, Frame, Precision, SegmentKind, Source, block, kind, node, segment, sentence,
};
use super::report::FileReport;
use the_adapter::IngestError;
use the_adapter::mat::{ArrayClass, NumericClass};

/// One file's L2 artifact, opened for reading.
///
/// Tables and sample columns are memory-mapped; each zstd frame of value blocks is decompressed the first time one
/// of its blocks is read and kept for the life of the value, so a reader of text and scalars (the IR lowering) never
/// inflates the bulk frame.
///
/// # Examples
///
/// A one-sentence file (its text and a `105 x 2` `rawData` holding 0 to 209 in MATLAB's column-major order), parsed
/// into an artifact in `dir` and read back:
///
/// ```
/// # use the_ingest::mat::testing::{WriteOptions, write_mat};
/// # use the_ingest::mat::{Char, Data, Numeric, Struct, Value};
/// # let sentences = Value::Struct(Struct {
/// #   dims: [1, 1].into(),
/// #   fields: vec!["content".to_owned(), "rawData".to_owned()],
/// #   values: vec![
/// #     Value::Char(Char::from_text("Hello there")),
/// #     Value::Numeric(Numeric::new([105, 2], Data::F32((0..210_u16).map(f32::from).collect()))),
/// #   ],
/// # });
/// # let bytes = write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?;
/// # let work = tempfile::tempdir()?;
/// # let dir = work.path().join("l2");
/// # the_data::zuco1::write_l2(std::io::Cursor::new(bytes), "resultsZAB_NR.mat".as_ref(), &dir, &the_store::Cancel::new(), &mut |_| {})?;
/// use the_data::zuco1::L2File;
/// use the_data::zuco1::layout::{EEG_CHANNELS, Frame, sentence};
///
/// let l2 = L2File::open(&dir)?;
/// let nodes = l2.nodes()?;
/// let kinds = l2.kinds()?;
/// let first_text = nodes.iter().zip(kinds).find_map(|(row, &kinds)| l2.text(row, kinds).transpose()).transpose()?;
/// assert_eq!(first_text.as_deref(), Some("Hello there"));
/// assert!(l2.is_inflated(Frame::Small) && !l2.is_inflated(Frame::Bulk), "text is in the small frame");
///
/// // The sentence's EEG, time-major: row 1 holds the second sample of every channel.
/// let [start, rows, _] = l2.sentences()?[0];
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
  nodes: Npy,
  /// [`layout::FIELDS_KINDS`].
  kinds: Npy,
  /// [`layout::FIELDS_DIMS`].
  dims: Npy,
  /// [`layout::FIELDS_BLOCKS`].
  blocks: Npy,
  /// Each [`Frame`]'s decompressed bytes, by code, filled on first use.
  frames: [OnceLock<Vec<u8>>; 2],
  /// [`layout::SENTENCES`].
  sentences: Npy,
  /// [`layout::SEGMENTS`].
  segments: Npy,
  /// [`layout::EEG`].
  eeg: Npy,
  /// [`layout::EEG_OWN`].
  eeg_own: Npy,
  /// [`layout::EEG_PREFIX`].
  eeg_prefix: Npy,
  /// [`layout::ET`].
  et: Npy,
}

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
  /// Opens the artifact in `dir`: reads `schema.json` and maps every table; no frame of value blocks is read yet.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact directory, as the store published it (or as [`L2Writer`](super::L2Writer) wrote it).
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] or [`IngestError::Json`] if `schema.json` cannot be read, [`IngestError::Store`]
  /// if a table cannot be mapped.
  pub fn open(dir: impl AsRef<Path>) -> Result<Self, IngestError> {
    let dir = dir.as_ref();
    let open = |relative: &str| Npy::open(dir.join(relative)).map_err(IngestError::from);
    let schema_path = dir.join(layout::SCHEMA);
    let text = fs::read(&schema_path).map_err(|source| IngestError::io(&schema_path, source))?;
    let schema: SchemaPatterns = serde_json::from_slice(&text).map_err(|source| IngestError::Json {
      path: schema_path,
      source,
    })?;

    Ok(Self {
      dir: dir.to_path_buf(),
      patterns: schema.paths.into_iter().map(|p| p.pattern).collect(),
      nodes: open(layout::FIELDS_INDEX)?,
      kinds: open(layout::FIELDS_KINDS)?,
      dims: open(layout::FIELDS_DIMS)?,
      blocks: open(layout::FIELDS_BLOCKS)?,
      frames: [OnceLock::new(), OnceLock::new()],
      sentences: open(layout::SENTENCES)?,
      segments: open(layout::SEGMENTS)?,
      eeg: open(layout::EEG)?,
      eeg_own: open(layout::EEG_OWN)?,
      eeg_prefix: open(layout::EEG_PREFIX)?,
      et: open(layout::ET)?,
    })
  }

  /// Reads `report.json` from an artifact directory, without opening the rest of the artifact.
  ///
  /// # Arguments
  ///
  /// * `dir` - the artifact directory.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] if `report.json` cannot be read, [`IngestError::Json`] if it does not parse.
  pub fn report(dir: impl AsRef<Path>) -> Result<FileReport, IngestError> {
    let path = dir.as_ref().join(layout::REPORT);
    let text = fs::read(&path).map_err(|source| IngestError::io(&path, source))?;
    serde_json::from_slice(&text).map_err(|source| IngestError::Json { path, source })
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
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the table does not have the expected shape or alignment.
  pub fn nodes(&self) -> Result<&[[u32; node::WIDTH]], IngestError> {
    self.table(&self.nodes, layout::FIELDS_INDEX)
  }

  /// Kind rows, one per value, row for row with [`L2File::nodes`]; columns as in [`kind`].
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the table does not have the expected shape or alignment.
  pub fn kinds(&self) -> Result<&[[u8; kind::WIDTH]], IngestError> {
    self.table(&self.kinds, layout::FIELDS_KINDS)
  }

  /// Sentence rows, one per sentence; columns as in [`sentence`].
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the table does not have the expected shape or alignment.
  pub fn sentences(&self) -> Result<&[[u64; sentence::WIDTH]], IngestError> {
    self.table(&self.sentences, layout::SENTENCES)
  }

  /// Segment rows, one per fixation slot; columns as in [`segment`].
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the table does not have the expected shape or alignment.
  pub fn segments(&self) -> Result<&[[i64; segment::WIDTH]], IngestError> {
    self.table(&self.segments, layout::SEGMENTS)
  }

  /// The concatenated dims of every value; a value's are at its [`node::DIMS_START`] for [`node::NDIMS`] entries.
  ///
  /// # Errors
  ///
  /// [`IngestError::Store`] if the dims column is not `uint32`.
  pub fn dims(&self) -> Result<&[u32], IngestError> {
    Ok(self.dims.as_slice()?)
  }

  /// The dims of a fields-index row: empty for a zero-byte `[]`.
  ///
  /// # Arguments
  ///
  /// * `row` - a row of [`L2File::nodes`].
  ///
  /// # Errors
  ///
  /// As [`L2File::dims`]; [`IngestError::Layout`] if the row's range lies outside the dims column.
  pub fn dims_of(&self, row: &[u32; node::WIDTH]) -> Result<&[u32], IngestError> {
    let start = row[node::DIMS_START] as usize;
    self
      .dims()?
      .get(start..start.saturating_add(row[node::NDIMS] as usize))
      .ok_or_else(|| self.layout(format!("dims {start}+{} out of range", row[node::NDIMS])))
  }

  /// The bytes of value block `id`, decompressing its frame on first use.
  ///
  /// # Arguments
  ///
  /// * `id` - the block id: a fields-index row's `REF` (or `AUX`, for a complex value's imaginary part) when its
  ///   source is [`Source::Block`].
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the blocks table is malformed, `id` is out of range, the block names an unknown frame
  /// or lies beyond it, or the frame holds more bytes than its blocks; [`IngestError::Store`] or [`IngestError::Io`]
  /// if the frame cannot be read.
  pub fn block(&self, id: u32) -> Result<&[u8], IngestError> {
    let blocks: &[[u64; block::WIDTH]] = self.table(&self.blocks, layout::FIELDS_BLOCKS)?;
    let row = blocks
      .get(id as usize)
      .ok_or_else(|| self.layout(format!("block {id} out of range")))?;
    let frame = Frame::from_code(row[block::FRAME])
      .ok_or_else(|| self.layout(format!("block {id} names frame {}", row[block::FRAME])))?;
    let (offset, len) = (to_usize(row[block::OFFSET]), to_usize(row[block::BYTES]));
    self
      .frame(frame, blocks)?
      .get(offset..offset.saturating_add(len))
      .ok_or_else(|| self.layout(format!("block {id} ({offset}+{len}) beyond {}", frame.path())))
  }

  /// Whether `frame` has been decompressed: a reader that never touched one of its blocks leaves it on disk.
  ///
  /// # Arguments
  ///
  /// * `frame` - the frame to ask about.
  #[must_use]
  pub fn is_inflated(&self, frame: Frame) -> bool {
    self.frames[frame as usize].get().is_some()
  }

  /// `frame`'s decompressed bytes, read on first use and kept; `blocks` is the blocks table, which gives its size.
  fn frame(&self, frame: Frame, blocks: &[[u64; block::WIDTH]]) -> Result<&[u8], IngestError> {
    let cell = &self.frames[frame as usize];
    if let Some(bytes) = cell.get() {
      return Ok(bytes);
    }

    // Two threads racing here both read the frame; the loser's copy is dropped.
    let bytes = read_frame(&self.dir, frame, blocks)?;

    Ok(cell.get_or_init(|| bytes))
  }

  /// The class of the file's sample columns, from the dtype of [`layout::EEG`]: `single` (`f32`) for ZuCo 1.0,
  /// `double` (`f64`) for ZuCo 2.0.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the column is neither `f32` nor `f64`, or the other sample columns disagree.
  pub fn precision(&self) -> Result<Precision, IngestError> {
    let of = |npy: &Npy, name: &str| match npy.dtype() {
      Dtype::F32 => Ok(Precision::Single),
      Dtype::F64 => Ok(Precision::Double),
      other => Err(self.layout(format!("{name} has dtype {other:?}, not f32 or f64"))),
    };
    let precision = of(&self.eeg, layout::EEG)?;
    for (npy, name) in [
      (&self.eeg_own, layout::EEG_OWN),
      (&self.eeg_prefix, layout::EEG_PREFIX),
      (&self.et, layout::ET),
    ] {
      if of(npy, name)? != precision {
        return Err(self.layout(format!("{name} is not of {}'s precision", layout::EEG)));
      }
    }

    Ok(precision)
  }

  /// Rows `start..start + rows` of sentence EEG ([`layout::EEG`]), as little-endian bytes of the file's
  /// [`precision`](Self::precision), time-major: 105 values per row.
  ///
  /// # Arguments
  ///
  /// * `start` - the first row, as a [`sentence::EEG_START`] or [`segment::START`] gives it.
  /// * `rows` - how many rows; 0 gives an empty slice.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn eeg_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.eeg, EEG_CHANNELS, start, rows, layout::EEG)
  }

  /// Rows `start..start + rows` of own segment EEG ([`layout::EEG_OWN`]), as little-endian bytes of the file's
  /// precision, 105 per row.
  ///
  /// # Arguments
  ///
  /// * `start` - the first row, as a [`segment::OWN_START`] gives it.
  /// * `rows` - how many rows.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn eeg_own_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.eeg_own, EEG_CHANNELS, start, rows, layout::EEG_OWN)
  }

  /// Rows `start..start + rows` of whole prefix slices ([`layout::EEG_PREFIX`]), as little-endian bytes of the
  /// file's precision, 105 per row.
  ///
  /// # Arguments
  ///
  /// * `start` - the first row, as a [`segment::PREFIX_START`] gives it.
  /// * `rows` - how many rows: a prefix slice has [`segment::ROWS_IN`] plus [`segment::OWN_ROWS`].
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn eeg_prefix_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.eeg_prefix, EEG_CHANNELS, start, rows, layout::EEG_PREFIX)
  }

  /// Rows `start..start + rows` of eye tracking ([`layout::ET`]), as little-endian bytes of the file's precision, 4
  /// per row (time in ms, gaze x, gaze y, pupil).
  ///
  /// # Arguments
  ///
  /// * `start` - the first row, as a [`segment::ET_START`] gives it.
  /// * `rows` - how many rows.
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the rows lie outside the column.
  pub fn et_bytes(&self, start: u64, rows: u64) -> Result<&[u8], IngestError> {
    self.rows(&self.et, ET_CHANNELS, start, rows, layout::ET)
  }

  /// A leaf value's data bytes, wherever its source keeps them, always as one contiguous slice. Numbers are in the
  /// class's type (little-endian), logicals one byte each, chars UTF-16 code units.
  ///
  /// # Arguments
  ///
  /// * `row` - the value's fields-index row.
  /// * `kinds` - the value's kind row (the same row index in [`L2File::kinds`]).
  ///
  /// # Errors
  ///
  /// [`IngestError::Layout`] if the row names a source, block, sentence or segment that does not exist, a segment
  /// whose kind holds no samples, or one whose start or count is negative; as [`L2File::block`] for a block.
  pub fn value_bytes(&self, row: &[u32; node::WIDTH], kinds: [u8; kind::WIDTH]) -> Result<Cow<'_, [u8]>, IngestError> {
    let reference = row[node::REF];
    let source = Source::from_code(kinds[kind::SOURCE]).ok_or_else(|| self.layout("unknown source code".into()))?;
    let segment_row = || {
      self
        .segments()?
        .get(reference as usize)
        .ok_or_else(|| self.layout(format!("segment {reference} out of range")))
    };

    Ok(match source {
      Source::None => Cow::Borrowed(&[][..]),
      Source::Block => Cow::Borrowed(self.block(reference)?),
      Source::Sentence => {
        let s = self
          .sentences()?
          .get(reference as usize)
          .ok_or_else(|| self.layout(format!("sentence {reference} out of range")))?;
        Cow::Borrowed(self.eeg_bytes(s[sentence::EEG_START], s[sentence::ROWS])?)
      }
      Source::Segment => {
        let s = segment_row()?;
        let count = |column: usize| self.segment_count(reference, s, column);
        match SegmentKind::from_code(s[segment::KIND]) {
          Some(SegmentKind::Slice) => Cow::Borrowed(self.eeg_bytes(count(segment::START)?, count(segment::ROWS_IN)?)?),
          Some(SegmentKind::Own) => {
            Cow::Borrowed(self.eeg_own_bytes(count(segment::OWN_START)?, count(segment::OWN_ROWS)?)?)
          }
          Some(SegmentKind::PrefixSlice) => Cow::Borrowed(self.eeg_prefix_bytes(
            count(segment::PREFIX_START)?,
            count(segment::ROWS_IN)?.saturating_add(count(segment::OWN_ROWS)?),
          )?),
          _ => return Err(self.layout(format!("segment {reference} holds no samples"))),
        }
      }
      Source::Et => {
        let s = segment_row()?;
        if EtKind::from_code(s[segment::ET_KIND]) != Some(EtKind::Samples) {
          return Err(self.layout(format!("segment {reference} holds no eye tracking")));
        }
        let count = |column: usize| self.segment_count(reference, s, column);
        Cow::Borrowed(self.et_bytes(count(segment::ET_START)?, count(segment::ET_ROWS)?)?)
      }
    })
  }

  /// A char value as text (lone surrogates as U+FFFD), or `None` for a value of another class or a zero-byte `[]`.
  ///
  /// # Arguments
  ///
  /// * `row` - the value's fields-index row.
  /// * `kinds` - the value's kind row (the same row index in [`L2File::kinds`]).
  ///
  /// # Errors
  ///
  /// As [`L2File::value_bytes`].
  pub fn text(&self, row: &[u32; node::WIDTH], kinds: [u8; kind::WIDTH]) -> Result<Option<String>, IngestError> {
    if kinds[kind::CLASS] != ArrayClass::Char.code() {
      return Ok(None);
    }

    let mut text = String::new();
    decode_utf16(&self.value_bytes(row, kinds)?, &mut text);

    Ok(Some(text))
  }

  /// A real numeric or logical value of exactly one element, as `f64`; `None` for any other value (`[]`, `1 x 0`, a
  /// vector, a char, a container, a complex number). A logical reads as 0 or 1; a 64-bit integer beyond 2^53 rounds.
  ///
  /// # Arguments
  ///
  /// * `row` - the value's fields-index row.
  /// * `kinds` - the value's kind row (the same row index in [`L2File::kinds`]).
  ///
  /// # Errors
  ///
  /// As [`L2File::value_bytes`], and [`IngestError::Layout`] if the bytes do not hold one element of the class.
  pub fn scalar(&self, row: &[u32; node::WIDTH], kinds: [u8; kind::WIDTH]) -> Result<Option<f64>, IngestError> {
    let dims = self.dims_of(row)?;
    let single = row[node::NDIMS] > 0 && dims.iter().all(|&d| d == 1);
    let Some(class) = NumericClass::from_code(kinds[kind::CLASS]) else {
      return Ok(None);
    };
    if !single || kinds[kind::FLAGS] & kind::COMPLEX != 0 {
      return Ok(None);
    }

    let bytes = self.value_bytes(row, kinds)?;
    let wrong = || {
      self.layout(format!(
        "a scalar of path {} holds {} bytes",
        row[node::PATH],
        bytes.len()
      ))
    };
    if kinds[kind::FLAGS] & kind::LOGICAL != 0 {
      return bytes.first().map(|&b| Some(f64::from(b))).ok_or_else(wrong);
    }
    let value = match class {
      NumericClass::Double => bytes.as_ref().try_into().map(f64::from_le_bytes).ok(),
      NumericClass::Single => bytes.as_ref().try_into().map(|b| f64::from(f32::from_le_bytes(b))).ok(),
      NumericClass::Int8 => bytes.as_ref().try_into().map(|b| f64::from(i8::from_le_bytes(b))).ok(),
      NumericClass::UInt8 => bytes.as_ref().try_into().map(|b| f64::from(u8::from_le_bytes(b))).ok(),
      NumericClass::Int16 => bytes.as_ref().try_into().map(|b| f64::from(i16::from_le_bytes(b))).ok(),
      NumericClass::UInt16 => bytes.as_ref().try_into().map(|b| f64::from(u16::from_le_bytes(b))).ok(),
      NumericClass::Int32 => bytes.as_ref().try_into().map(|b| f64::from(i32::from_le_bytes(b))).ok(),
      NumericClass::UInt32 => bytes.as_ref().try_into().map(|b| f64::from(u32::from_le_bytes(b))).ok(),
      // 64-bit integers wider than 2^53 round; ZuCo stores none.
      #[expect(clippy::cast_precision_loss, reason = "an f64 view of a 64-bit integer")]
      NumericClass::Int64 => bytes.as_ref().try_into().map(|b| i64::from_le_bytes(b) as f64).ok(),
      #[expect(clippy::cast_precision_loss, reason = "an f64 view of a 64-bit integer")]
      NumericClass::UInt64 => bytes.as_ref().try_into().map(|b| u64::from_le_bytes(b) as f64).ok(),
    };

    value.map(Some).ok_or_else(wrong)
  }

  /// Column `column` of segment row `s` (segment `reference`) as a start or count; a [`IngestError::Layout`] when it
  /// is negative, as [`NONE`](layout::NONE) is, since a sample-bearing segment must name where its samples are.
  fn segment_count(&self, reference: u32, s: &[i64; segment::WIDTH], column: usize) -> Result<u64, IngestError> {
    u64::try_from(s[column])
      .map_err(|_| self.layout(format!("segment {reference} has {} in column {column}", s[column])))
  }

  /// A [`IngestError::Layout`] naming this artifact and `reason`.
  pub(crate) fn layout(&self, reason: String) -> IngestError {
    IngestError::Layout {
      dir: self.dir.clone(),
      reason,
    }
  }

  /// Rows `start..start + rows` of a `(n, width)` float column, as bytes; a layout error naming `name` if out of
  /// range.
  fn rows<'a>(
    &'a self,
    npy: &'a Npy,
    width: usize,
    start: u64,
    rows: u64,
    name: &str,
  ) -> Result<&'a [u8], IngestError> {
    let out_of_range = || self.layout(format!("{name} rows {start}+{rows} out of range"));
    let row_bytes = (width * if npy.dtype() == Dtype::F64 { 8 } else { 4 }) as u64;
    let from = start.checked_mul(row_bytes).ok_or_else(out_of_range)?;
    let to = start
      .checked_add(rows)
      .and_then(|end| end.checked_mul(row_bytes))
      .ok_or_else(out_of_range)?;

    npy.data().get(to_usize(from)..to_usize(to)).ok_or_else(out_of_range)
  }

  /// An `(n, W)` table as rows; a layout error naming `name` for another shape or a misaligned map.
  fn table<'a, T: NpyDtype, const W: usize>(&self, npy: &'a Npy, name: &str) -> Result<&'a [[T; W]], IngestError>
  where
    [T; W]: bytemuck::Pod,
  {
    if npy.shape().len() != 2 || npy.shape()[1] != W as u64 {
      return Err(self.layout(format!("{name} has shape {:?}, expected (n, {W})", npy.shape())));
    }

    bytemuck::try_cast_slice(npy.as_slice::<T>()?).map_err(|error| self.layout(format!("{name}: {error:?}")))
  }
}

/// Appends UTF-16 code units (little-endian byte pairs) to `out` as text, lone surrogates as U+FFFD: how every reader
/// of L2 (the digest, the IR lowering) turns a MATLAB char into a string.
pub(crate) fn decode_utf16(units: &[u8], out: &mut String) {
  out.extend(
    char::decode_utf16(units.as_chunks::<2>().0.iter().map(|&unit| u16::from_le_bytes(unit)))
      .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)),
  );
}

// The blocks table gives the decompressed size, so a frame is read into one allocation of exactly that size: growing
// it by doubling left about one blob of allocator memory behind per file (measured: 101 MB for one digest, 759 MB for
// eight in one process).
/// Decompresses `frame` of the artifact in `dir`, checking it holds exactly the bytes its rows of `blocks` cover.
fn read_frame(dir: &Path, frame: Frame, blocks: &[[u64; block::WIDTH]]) -> Result<Vec<u8>, IngestError> {
  let layout_error = |reason: String| IngestError::Layout {
    dir: dir.to_path_buf(),
    reason,
  };
  let size = blocks
    .iter()
    .filter(|row| row[block::FRAME] == frame as u64)
    .map(|row| row[block::OFFSET].saturating_add(row[block::BYTES]))
    .max()
    .unwrap_or(0);
  let path = dir.join(frame.path());
  let mut blob = vec![0; to_usize(size)];
  let mut reader = Blob::open(&path)?;
  reader
    .read_exact(&mut blob)
    .map_err(|source| IngestError::io(&path, source))?;
  if reader.read(&mut [0]).map_err(|source| IngestError::io(&path, source))? != 0 {
    return Err(layout_error(format!(
      "{} holds more than its blocks' {size} bytes",
      frame.path()
    )));
  }

  Ok(blob)
}

// Offsets inside one artifact, which is mapped into memory, always fit the address space.
/// `value` as a `usize`, saturating.
fn to_usize(value: u64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}
