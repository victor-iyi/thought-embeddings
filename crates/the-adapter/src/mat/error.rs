//! Errors of the MAT v5 reader, each with the byte offset and the MATLAB path it occurred at.
//!
//! [`MatError`] says what kind of failure it was (the input could not be read, ended early, does not inflate, is
//! structurally wrong, or holds a class the reader does not decode); [`Malformed`] details a structural defect, and
//! [`Location`] says where.
//!
//! # Examples
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::mat::{MatError, MatFile};
//!
//! let error = MatFile::from_reader(Cursor::new(vec![0_u8; 16])).err().expect("16 bytes are no MAT file");
//! assert!(matches!(error, MatError::NotMat(_)));
//! assert!(error.location().is_none());
//! ```

use std::fmt;
use std::io;
use std::path::PathBuf;

use super::types::{ArrayClass, DataType, NumericClass};

/// Where in a file an error occurred: the top-level element, the offset inside it and the MATLAB path being read.
///
/// Its [`Display`](fmt::Display) reads `at trials(3).content (byte 96 of the inflated element at file byte 128)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Location {
  /// File offset of the top-level element's tag.
  pub element: u64,
  /// Offset inside that element's data, in inflated bytes when the element is compressed.
  pub offset: u64,
  /// Whether the element is `miCOMPRESSED`.
  pub compressed: bool,
  /// The MATLAB path of the value being read, such as `trials(17).channel(3).samples{2}`; empty at top level.
  pub path: String,
}

impl Location {
  /// A location in the file outside any element (the header or a top-level tag).
  ///
  /// # Arguments
  ///
  /// * `offset` - The file offset, in bytes from the start of the file.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::Location;
  ///
  /// let at = Location::file(128);
  /// assert_eq!(at.to_string(), "at <top level> (byte 0 of the element at file byte 128)");
  /// ```
  #[must_use]
  pub fn file(offset: u64) -> Self {
    Self {
      element: offset,
      offset: 0,
      compressed: false,
      path: String::new(),
    }
  }
}

impl fmt::Display for Location {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let path = if self.path.is_empty() {
      "<top level>"
    } else {
      &self.path
    };

    let kind = if self.compressed { "inflated " } else { "" };

    write!(
      f,
      "at {path} (byte {} of the {kind}element at file byte {})",
      self.offset, self.element
    )
  }
}

/// A structural defect in the file: bytes that read but cannot be what the format says they are.
///
/// # Examples
///
/// A top-level element whose tag names a type no variable can have:
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::mat::testing::header;
/// use the_adapter::mat::{ByteOrder, DataType, Malformed, MatFile};
///
/// let mut bytes = header(ByteOrder::Little);
/// bytes.extend_from_slice(&DataType::Double.code().to_le_bytes());
/// bytes.extend_from_slice(&8_u32.to_le_bytes());
/// bytes.extend_from_slice(&[0; 8]);
///
/// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
/// let error = file.next_variable().err().expect("a bare miDOUBLE is no variable");
///
/// assert!(matches!(error.malformed(), Some(Malformed::UnexpectedType { .. })));
/// assert_eq!(error.location().map(|at| at.element), Some(128));
/// # Ok::<(), the_adapter::mat::MatError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum Malformed {
  /// A tag whose type or length cannot be valid.
  #[error("invalid data element tag (type {dtype}, {len} bytes)")]
  BadTag {
    /// The type code read.
    dtype: u32,
    /// The length read.
    len: u32,
  },
  /// A data element of the wrong type for its position.
  #[error("expected {expected}, found data type {found}")]
  UnexpectedType {
    /// What the format requires here.
    expected: &'static str,
    /// The type code found.
    found: u32,
  },
  /// A data element longer than what remains of its parent.
  #[error("element of {len} bytes overruns its parent ({remaining} bytes left)")]
  ElementBeyondParent {
    /// The element's length.
    len: u64,
    /// Bytes left in the parent.
    remaining: u64,
  },
  /// A payload whose value count disagrees with the dimensions.
  #[error("payload holds {found} values but the dimensions need {expected}")]
  LengthMismatch {
    /// Values the dimensions require.
    expected: u64,
    /// Values the payload holds (or its byte length when it is not a whole number of values).
    found: u64,
  },
  /// Dimensions whose product overflows the address space.
  #[error("dimensions overflow the address space")]
  DimsOverflow,
  /// Dimensions that are negative or missing.
  #[error("invalid dimensions: {0}")]
  BadDims(&'static str),
  /// More nested arrays than the reader allows.
  #[error("arrays nest deeper than {limit} levels")]
  DepthExceeded {
    /// The limit.
    limit: usize,
  },
  /// An array class code outside the format.
  #[error("unknown array class {0}")]
  UnknownClass(u8),
  /// A narrow storage type holding a value its class cannot represent exactly.
  #[error("{storage} payload does not convert exactly to class {class}")]
  LossyStorage {
    /// The array's class.
    class: NumericClass,
    /// The storage type.
    storage: DataType,
  },
  /// Struct field names that are not NUL-padded UTF-8 of a consistent length.
  #[error("invalid struct field names: {0}")]
  BadFieldNames(&'static str),
  /// A logical array holding a value other than 0 or 1.
  #[error("logical array holds a value other than 0 or 1")]
  BadLogical,
  /// A char payload that is not valid text in its storage encoding.
  #[error("char payload is not valid {0}")]
  BadText(&'static str),
  /// A struct array with no fields but more elements than the reader accepts (its elements cost no bytes).
  #[error("struct array with no fields claims {numel} elements; at most {limit} are read")]
  FieldlessStruct {
    /// Elements the dimensions claim.
    numel: u64,
    /// The most the reader accepts.
    limit: u64,
  },
  /// A compressed element that goes on long after its matrix ends (MATLAB writes nothing there).
  #[error("more than {limit} bytes follow the matrix in its compressed element")]
  TrailingData {
    /// The most bytes the reader reads past the matrix to reach the element's checksum.
    limit: u64,
  },
}

/// Everything that can go wrong reading a MAT v5 file.
///
/// Errors raised inside an element carry a boxed [`Location`] (see [`MatError::location`]). Its path is built only
/// when an error is raised, so reading a well-formed file never formats or allocates one.
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::mat::MatFile;
///
/// let error = MatFile::from_reader(Cursor::new(vec![0_u8; 16])).err().expect("16 bytes are no MAT file");
/// assert!(error.to_string().starts_with("not a MAT v5 file: "), "{error}");
///
/// let missing = MatFile::open("no-such-file.mat").err().expect("the file does not exist");
/// assert_eq!(missing.to_string(), "cannot open no-such-file.mat");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum MatError {
  /// The file could not be opened.
  #[error("cannot open {path}")]
  Open {
    /// The path.
    path: PathBuf,
    /// The underlying error.
    source: io::Error,
  },
  /// The input is not a MAT v5 file.
  #[error("not a MAT v5 file: {0}")]
  NotMat(String),
  /// An I/O error while reading.
  #[error("cannot read the file {at}")]
  Io {
    /// Where it occurred.
    at: Box<Location>,
    /// The underlying error.
    source: io::Error,
  },
  /// The input ended inside an element.
  #[error("the file ends early, {at}")]
  Truncated {
    /// Where it occurred.
    at: Box<Location>,
  },
  /// A compressed element is not a valid zlib stream, or its checksum does not match its data.
  #[error("the compressed data is corrupt {at}")]
  Corrupt {
    /// Where it occurred.
    at: Box<Location>,
    /// The decoder's error.
    source: io::Error,
  },
  /// A structural defect.
  #[error("{kind} {at}")]
  Malformed {
    /// What is wrong.
    kind: Malformed,
    /// Where it occurred.
    at: Box<Location>,
  },
  /// An array class this reader does not decode (object, sparse, function handle, opaque).
  #[error("this reader does not decode MATLAB class {class}, found {at}")]
  Unsupported {
    /// The class.
    class: ArrayClass,
    /// Where it occurred.
    at: Box<Location>,
  },
  /// A variable of the wrong class for the requested reader.
  #[error("variable {name:?} is {found}, not a {expected}")]
  WrongClass {
    /// The variable.
    name: String,
    /// The class the caller asked for.
    expected: &'static str,
    /// The class found (`empty` for a zero-byte array).
    found: &'static str,
  },
}

impl MatError {
  /// The location of the error, when it occurred inside the file.
  ///
  /// `None` for [`MatError::Open`], [`MatError::NotMat`] and [`MatError::WrongClass`].
  #[must_use]
  pub fn location(&self) -> Option<&Location> {
    match self {
      Self::Io { at, .. }
      | Self::Truncated { at }
      | Self::Corrupt { at, .. }
      | Self::Malformed { at, .. }
      | Self::Unsupported { at, .. } => Some(at),
      Self::Open { .. } | Self::NotMat(_) | Self::WrongClass { .. } => None,
    }
  }

  /// The structural defect, if this is a [`MatError::Malformed`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::{Location, Malformed, MatError};
  ///
  /// let error = MatError::Malformed { kind: Malformed::BadLogical, at: Box::new(Location::file(128)) };
  /// assert_eq!(error.malformed(), Some(&Malformed::BadLogical));
  /// assert_eq!(error.location().map(|at| at.element), Some(128));
  /// ```
  #[must_use]
  pub fn malformed(&self) -> Option<&Malformed> {
    if let Self::Malformed { kind, .. } = self {
      Some(kind)
    } else {
      None
    }
  }

  /// Classifies an I/O error from reading inside an element at `at`.
  ///
  /// An early end of input is [`MatError::Truncated`]; invalid input or data (what the zlib decoder reports for a
  /// corrupt stream) is [`MatError::Corrupt`]; anything else is [`MatError::Io`].
  pub(crate) fn from_io(source: io::Error, at: Location) -> Self {
    let at = Box::new(at);

    match source.kind() {
      io::ErrorKind::UnexpectedEof => Self::Truncated { at },
      io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData => Self::Corrupt { at, source },
      _ => Self::Io { at, source },
    }
  }
}

/// The reader's result type: [`MatError`] unless stated.
pub type Result<T, E = MatError> = std::result::Result<T, E>;
