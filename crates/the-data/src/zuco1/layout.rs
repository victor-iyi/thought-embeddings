//! The on-disk layout of one file's L2 artifact: file names, table columns and the codes stored in them.
//!
//! Every table is an NPY file (little-endian, C order) that `numpy.load(path, mmap_mode='r')` opens on its own;
//! `fields/schema.json` repeats the column names below so a reader needs no Rust.
//!
//! The tables are indexed by the column constants of [`block`], [`sentence`], [`segment`], [`node`] and [`kind`];
//! the small codes stored in them are [`Source`], [`Frame`], [`SegmentKind`] and [`EtKind`], each with `from_code`
//! for reading a code back.
//!
//! # Examples
//!
//! ```
//! use the_data::zuco1::layout::{self, SegmentKind, segment};
//!
//! // A segment row read from `index/segments.npy` is indexed by its column constants.
//! let mut row = [layout::NONE; segment::WIDTH];
//! row[segment::KIND] = SegmentKind::PrefixSlice as i64;
//! assert_eq!(SegmentKind::from_code(row[segment::KIND]), Some(SegmentKind::PrefixSlice));
//! assert_eq!(segment::NAMES[segment::PREFIX_START], "prefix_start");
//! assert_eq!(layout::GROUPS.iter().filter(|g| layout::EEG_PREFIX.starts_with(*g)).count(), 1);
//! ```

use serde::Serialize;

// 2: prefix slices are stored whole in their own column (the lowering adopts it instead of reassembling them), and
// char and one-element values have a zstd frame of their own (the lowering reads only those, not the whole blob).
/// Version of this layout; part of every L2 recipe, so a change re-parses instead of misreading.
pub const LAYOUT_VERSION: u32 = 2;

/// The variable every ZuCo `results*.mat` file holds: a `1 x N` struct array, one element per sentence.
pub const VARIABLE: &str = "sentenceData";

/// The floating class of a file's sample matrices, and so of its sample columns ([`EEG`], [`EEG_OWN`],
/// [`EEG_PREFIX`], [`ET`]): `single` (`f32`) in ZuCo 1.0, `double` (`f64`) in ZuCo 2.0.
///
/// A `rawData`, `rawEEG{}` or `rawET{}` value of the other class is not a sample matrix of that file: it is kept as
/// a generic value, as any other shape is.
///
/// # Examples
///
/// ```
/// use the_data::zuco1::layout::Precision;
///
/// assert_eq!(Precision::Double.bytes(), 8);
/// assert_eq!(Precision::Single.class_name(), "single");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
  /// `single`: the columns are little-endian `f32`.
  Single,
  /// `double`: the columns are little-endian `f64`.
  Double,
}

impl Precision {
  /// Bytes per sample value.
  #[must_use]
  pub const fn bytes(self) -> usize {
    match self {
      Self::Single => 4,
      Self::Double => 8,
    }
  }

  /// The MATLAB class of the sample matrices (`single`, `double`).
  #[must_use]
  pub const fn class_name(self) -> &'static str {
    match self {
      Self::Single => "single",
      Self::Double => "double",
    }
  }
}

/// EEG channels: rows of a `rawData` or `rawEEG` matrix.
pub const EEG_CHANNELS: usize = 105;

/// Eye-tracking channels of a `rawET` matrix: time (ms), gaze x, gaze y, pupil.
pub const ET_CHANNELS: usize = 4;

/// The pattern of a sentence's EEG matrix (`105 x T`, of the file's [`Precision`]).
pub const RAW_DATA: &str = "sentenceData.rawData";

/// The pattern of one fixation's EEG segment (`105 x T` inside the word's `rawEEG` cell).
pub const RAW_EEG: &str = "sentenceData.word.rawEEG{}";

/// The pattern of one fixation's eye-tracking segment (`4 x T` inside the word's `rawET` cell).
pub const RAW_ET: &str = "sentenceData.word.rawET{}";

/// The pattern whose struct elements are words.
pub const WORD: &str = "sentenceData.word";

/// Sentence EEG, `(rows, 105)` in the file's [`Precision`]: every `105 x T` `rawData`, time-major, in sentence
/// order.
pub const EEG: &str = "samples/eeg.npy";

/// Segment EEG not held in a sentence buffer, `(rows, 105)` in the file's [`Precision`]: every
/// [own](SegmentKind::Own) segment, in segment order.
pub const EEG_OWN: &str = "samples/eeg_own.npy";

// A prefix slice's head is already in a sentence buffer; storing the whole segment (its head twice) lets every reader
// take it as one contiguous run, so the lowering adopts this file instead of reading the rows back and writing them.
/// Prefix slices, whole, `(rows, 105)` in the file's [`Precision`]: every [prefix slice](SegmentKind::PrefixSlice)
/// segment, head and tail, in segment order; its first [`ROWS_IN`](segment::ROWS_IN) rows repeat (bit for bit,
/// verified) the end of its buffer in [`EEG`].
pub const EEG_PREFIX: &str = "samples/eeg_prefix.npy";

/// Eye tracking, `(rows, 4)` in the file's [`Precision`]: every `4 x T` `rawET` segment, time-major, in file order.
pub const ET: &str = "samples/et.npy";

/// One row per sentence, `(sentences, 3)` u64: see [`sentence`].
pub const SENTENCES: &str = "index/sentences.npy";

/// One row per fixation slot (sentence, word, cell index), `(segments, W)` i64 with `W` = [`segment::WIDTH`]: see
/// [`segment`].
pub const SEGMENTS: &str = "index/segments.npy";

/// One row per value of the whole tree in file (depth-first) order, `(values, 8)` u32: see [`node`].
pub const FIELDS_INDEX: &str = "fields/fields_index.npy";

/// The small codes of every value, `(values, 5)` u8, row for row with [`FIELDS_INDEX`]: see [`kind`].
pub const FIELDS_KINDS: &str = "fields/fields_kinds.npy";

/// Every value's dimensions, concatenated, `(n,)` u32; a value's dims are `dims[start..start + ndims]`.
pub const FIELDS_DIMS: &str = "fields/dims.npy";

/// Where each unique value block is, `(blocks, 3)` u64: see [`block`].
pub const FIELDS_BLOCKS: &str = "fields/blocks.npy";

/// Unique value blocks of every [bulk](Frame::Bulk) value (identical bytes stored once), one zstd frame.
pub const FIELDS_BLOB: &str = "fields/fields.zst";

/// Unique value blocks of every [small](Frame::Small) value (identical bytes stored once), one zstd frame.
pub const FIELDS_SMALL: &str = "fields/small.zst";

/// The registry: path patterns, struct field sets, class and storage counts, column names.
pub const SCHEMA: &str = "fields/schema.json";

/// Deterministic counts: values by presence, NaNs, segments by kind and alignment, text, dedup bytes.
pub const REPORT: &str = "report.json";

/// The column groups, each with its own group hash for early cutoff.
pub const GROUPS: [&str; 3] = ["samples/", "index/", "fields/"];

/// Marks an absent reference in u32 columns.
pub const NO_REF: u32 = u32::MAX;

/// Marks an absent reference or offset in the i64 segment table.
pub const NONE: i64 = -1;

/// The alignment of a segment whose bytes are in no sentence buffer.
pub const ALIGNMENT_NONE: i64 = i64::MIN;

/// Columns of [`FIELDS_BLOCKS`].
pub mod block {
  /// Byte offset of the block inside its decompressed frame.
  pub const OFFSET: usize = 0;
  /// Length of the block in bytes.
  pub const BYTES: usize = 1;
  /// [`Frame`](super::Frame) code of the frame holding the block.
  pub const FRAME: usize = 2;
  /// Number of columns.
  pub const WIDTH: usize = 3;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["offset", "bytes", "frame"];
}

/// Columns of [`SENTENCES`].
pub mod sentence {
  /// First row of the sentence's EEG in [`EEG`](super::EEG).
  pub const EEG_START: usize = 0;
  /// Rows (samples) of the sentence's EEG; 0 without one.
  pub const ROWS: usize = 1;
  /// 1 if `rawData` is a `105 x T` matrix of the file's precision held in [`EEG`](super::EEG), else 0 (it is a
  /// generic value).
  pub const HAS_RAW: usize = 2;
  /// Number of columns.
  pub const WIDTH: usize = 3;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["eeg_start", "rows", "has_raw"];
}

/// Columns of [`SEGMENTS`].
pub mod segment {
  /// Sentence index.
  pub const SENTENCE: usize = 0;
  /// Word index inside the sentence's `word` struct array.
  pub const WORD: usize = 1;
  /// Index inside the word's `rawEEG` / `rawET` cell.
  pub const CELL: usize = 2;
  /// [`SegmentKind`](super::SegmentKind) code of the EEG segment.
  pub const KIND: usize = 3;
  /// The sentence whose buffer holds the segment's first rows, or [`NONE`](super::NONE).
  pub const BUFFER: usize = 4;
  /// First row in [`EEG`](super::EEG), or [`NONE`](super::NONE).
  pub const START: usize = 5;
  /// Rows read from [`EEG`](super::EEG).
  pub const ROWS_IN: usize = 6;
  /// First row in [`EEG_OWN`](super::EEG_OWN) of an own segment, or [`NONE`](super::NONE).
  pub const OWN_START: usize = 7;
  /// Rows no sentence buffer holds: all of an own segment's (in [`EEG_OWN`](super::EEG_OWN)), or a prefix slice's
  /// tail (the last rows of its copy in [`EEG_PREFIX`](super::EEG_PREFIX)); else 0.
  pub const OWN_ROWS: usize = 8;
  /// [`BUFFER`] minus [`SENTENCE`] (-1, 0 or +1) for a slice or prefix slice, else
  /// [`ALIGNMENT_NONE`](super::ALIGNMENT_NONE).
  pub const ALIGNMENT: usize = 9;
  /// [`EtKind`](super::EtKind) code of the eye-tracking segment.
  pub const ET_KIND: usize = 10;
  /// First row in [`ET`](super::ET), or [`NONE`](super::NONE).
  pub const ET_START: usize = 11;
  /// Rows in [`ET`](super::ET).
  pub const ET_ROWS: usize = 12;
  /// Row of the EEG cell element in the fields index, or [`NONE`](super::NONE).
  pub const EEG_NODE: usize = 13;
  /// Row of the eye-tracking cell element in the fields index, or [`NONE`](super::NONE).
  pub const ET_NODE: usize = 14;
  /// First row in [`EEG_PREFIX`](super::EEG_PREFIX) of a prefix slice, whose `ROWS_IN + OWN_ROWS` rows are there
  /// whole, or [`NONE`](super::NONE).
  pub const PREFIX_START: usize = 15;
  /// Number of columns.
  pub const WIDTH: usize = 16;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = [
    "sentence",
    "word",
    "cell",
    "kind",
    "buffer",
    "start",
    "rows_in",
    "own_start",
    "own_rows",
    "alignment",
    "et_kind",
    "et_start",
    "et_rows",
    "eeg_node",
    "et_node",
    "prefix_start",
  ];
}

/// Columns of [`FIELDS_INDEX`].
pub mod node {
  /// Path pattern id (`schema.json` `paths`).
  pub const PATH: usize = 0;
  /// Row of the enclosing struct or cell value, or [`NO_REF`](super::NO_REF) for the root.
  pub const PARENT: usize = 1;
  /// Sentence index (top-level element), or [`NO_REF`](super::NO_REF) for the root.
  pub const SENTENCE: usize = 2;
  /// The value's position in its parent: the struct element index for a field value, the cell index for a cell item.
  pub const ELEMENT: usize = 3;
  /// First entry of the value's dims in [`FIELDS_DIMS`](super::FIELDS_DIMS).
  pub const DIMS_START: usize = 4;
  /// Number of dims; 0 only for a zero-byte `[]`.
  pub const NDIMS: usize = 5;
  /// What [`Source`](super::Source) points at: block id, sentence index or segment row; [`NO_REF`](super::NO_REF)
  /// for none.
  pub const REF: usize = 6;
  /// Field set id for a struct, imaginary block id for a complex array, else [`NO_REF`](super::NO_REF).
  pub const AUX: usize = 7;
  /// Number of columns.
  pub const WIDTH: usize = 8;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = [
    "path",
    "parent",
    "sentence",
    "element",
    "dims_start",
    "ndims",
    "ref",
    "aux",
  ];
}

/// Columns of [`FIELDS_KINDS`].
pub mod kind {
  /// MATLAB class code (1 cell, 2 struct, 4 char, 6..15 numeric), or 0 for a zero-byte `[]`.
  pub const CLASS: usize = 0;
  /// Flag bits: [`LOGICAL`] and [`COMPLEX`].
  pub const FLAGS: usize = 1;
  /// Storage type code of the data as it was on disk (`miUINT8` = 2 ...), or 0.
  pub const STORAGE: usize = 2;
  /// Storage type code of the imaginary part, or 0.
  pub const IMAG_STORAGE: usize = 3;
  /// [`Source`](super::Source) code.
  pub const SOURCE: usize = 4;
  /// Number of columns.
  pub const WIDTH: usize = 5;
  /// Column names, in order.
  pub const NAMES: [&str; WIDTH] = ["class", "flags", "storage", "imag_storage", "source"];
  /// The array is `logical` (its class code is `uint8`'s).
  pub const LOGICAL: u8 = 1;
  /// The array has an imaginary part.
  pub const COMPLEX: u8 = 2;
}

/// Where a value's data lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Source {
  /// No data: a container, a zero-byte `[]` or a value with zero elements.
  None = 0,
  /// A value block, in [`FIELDS_BLOB`] or [`FIELDS_SMALL`] as its [`block::FRAME`] says: numeric data in the class's
  /// type (little-endian), logical as `u8` 0/1, char as UTF-16 code units (`u16`).
  Block = 1,
  /// The sentence's rows in [`EEG`].
  Sentence = 2,
  /// An EEG segment, described by a row of [`SEGMENTS`].
  Segment = 3,
  /// An eye-tracking segment, described by a row of [`SEGMENTS`].
  Et = 4,
}

impl Source {
  /// Every source, in code order.
  pub const ALL: [Self; 5] = [Self::None, Self::Block, Self::Sentence, Self::Segment, Self::Et];

  /// The source with this code, or `None` for a code no source has.
  ///
  /// # Arguments
  ///
  /// * `code` - a value of the [`kind::SOURCE`] column.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco1::layout::Source;
  ///
  /// assert_eq!(Source::from_code(Source::Segment as u8), Some(Source::Segment));
  /// assert_eq!(Source::from_code(5), None);
  /// ```
  #[must_use]
  pub fn from_code(code: u8) -> Option<Self> {
    Self::ALL.get(usize::from(code)).copied()
  }
}

/// Which zstd frame of `fields/` holds a value block.
///
/// The split is by value shape, not by meaning: a reader of text and scalars (the IR lowering) decompresses the
/// small frame alone, a few MB, instead of the whole blob.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum Frame {
  /// [`FIELDS_BLOB`]: every block of a value of two or more elements that is not char.
  Bulk = 0,
  /// [`FIELDS_SMALL`]: every block of a char value or of a value of exactly one element (a complex value's imaginary
  /// part goes with its real part).
  Small = 1,
}

impl Frame {
  /// Every frame, in code order.
  pub const ALL: [Self; 2] = [Self::Bulk, Self::Small];

  /// The frame with this code, or `None` for a code no frame has.
  ///
  /// # Arguments
  ///
  /// * `code` - a value of the [`block::FRAME`] column.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco1::layout::Frame;
  ///
  /// assert_eq!(Frame::from_code(1), Some(Frame::Small));
  /// assert_eq!(Frame::from_code(2), None);
  /// ```
  #[must_use]
  pub fn from_code(code: u64) -> Option<Self> {
    usize::try_from(code).ok().and_then(|code| Self::ALL.get(code)).copied()
  }

  /// The frame a value's blocks go to: [`Small`](Self::Small) for a char value or one of exactly one element.
  ///
  /// # Arguments
  ///
  /// * `char` - whether the value is of class `char`.
  /// * `numel` - the value's element count (the product of its dims).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco1::layout::Frame;
  ///
  /// assert_eq!(Frame::of(false, 1), Frame::Small);
  /// assert_eq!(Frame::of(true, 300), Frame::Small);
  /// assert_eq!(Frame::of(false, 105), Frame::Bulk);
  /// ```
  #[must_use]
  pub const fn of(char: bool, numel: usize) -> Self {
    if char || numel == 1 { Self::Small } else { Self::Bulk }
  }

  /// The artifact file holding the frame, relative to the artifact directory.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco1::layout::{FIELDS_SMALL, Frame};
  ///
  /// assert_eq!(Frame::Small.path(), FIELDS_SMALL);
  /// ```
  #[must_use]
  pub const fn path(self) -> &'static str {
    match self {
      Self::Bulk => FIELDS_BLOB,
      Self::Small => FIELDS_SMALL,
    }
  }
}

/// How an EEG segment's samples are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum SegmentKind {
  /// The slot has no `rawEEG` element (only `rawET`).
  Absent = 0,
  /// Every row is a contiguous run of one sentence buffer, verified bit for bit.
  Slice = 1,
  /// The first rows end a sentence buffer (verified); the whole segment is in [`EEG_PREFIX`].
  PrefixSlice = 2,
  /// Every row is in [`EEG_OWN`].
  Own = 3,
  /// Not a `105 x T` matrix of the file's precision (a `1 x 1` NaN placeholder, say): stored as a generic value.
  Other = 4,
}

impl SegmentKind {
  /// Every kind, in code order.
  pub const ALL: [Self; 5] = [Self::Absent, Self::Slice, Self::PrefixSlice, Self::Own, Self::Other];

  /// The kind with this code, or `None` for a code no kind has (a negative one included).
  ///
  /// # Arguments
  ///
  /// * `code` - a value of the [`segment::KIND`] column.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco1::layout::SegmentKind;
  ///
  /// assert_eq!(SegmentKind::from_code(3), Some(SegmentKind::Own));
  /// assert_eq!(SegmentKind::from_code(-1), None);
  /// ```
  #[must_use]
  pub fn from_code(code: i64) -> Option<Self> {
    usize::try_from(code).ok().and_then(|code| Self::ALL.get(code)).copied()
  }

  /// The name used in reports (`report.json`'s `segments.eeg` keys) and in `schema.json`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco1::layout::SegmentKind;
  ///
  /// assert_eq!(SegmentKind::PrefixSlice.name(), "prefix_slice");
  /// ```
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Absent => "absent",
      Self::Slice => "slice",
      Self::PrefixSlice => "prefix_slice",
      Self::Own => "own",
      Self::Other => "other",
    }
  }
}

/// How an eye-tracking segment is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum EtKind {
  /// The slot has no `rawET` element.
  Absent = 0,
  /// A `4 x T` matrix of the file's precision held in [`ET`].
  Samples = 1,
  /// Anything else: stored as a generic value.
  Other = 2,
}

impl EtKind {
  /// Every kind, in code order.
  pub const ALL: [Self; 3] = [Self::Absent, Self::Samples, Self::Other];

  /// The kind with this code, or `None` for a code no kind has (a negative one included).
  ///
  /// # Arguments
  ///
  /// * `code` - a value of the [`segment::ET_KIND`] column.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_data::zuco1::layout::EtKind;
  ///
  /// assert_eq!(EtKind::from_code(1), Some(EtKind::Samples));
  /// assert_eq!(EtKind::from_code(3), None);
  /// ```
  #[must_use]
  pub fn from_code(code: i64) -> Option<Self> {
    usize::try_from(code).ok().and_then(|code| Self::ALL.get(code)).copied()
  }

  /// The name used in reports (`report.json`'s `segments.et` keys) and in `schema.json`.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Absent => "absent",
      Self::Samples => "samples",
      Self::Other => "other",
    }
  }
}
