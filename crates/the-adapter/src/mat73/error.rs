//! What can go wrong reading a MAT v7.3 file, each error naming the MATLAB path of the value at fault.

use crate::hdf5::Hdf5Error;

/// What went wrong reading a MAT v7.3 file.
///
/// # Examples
///
/// An error inside a value names the value by its MATLAB path, built as the error travels up:
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::mat::{Char, Data, Dims, Numeric, Struct, Value};
/// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
/// use the_adapter::mat73::{Mat73Error, Mat73File};
///
/// let trials = Value::Struct(Struct {
///   dims: Dims::row(2),
///   fields: vec!["samples".into()],
///   values: (0..2).map(|i| Value::Numeric(Numeric::new([1, 100], Data::F64(vec![f64::from(i); 100])))).collect(),
/// });
/// let note = Value::Char(Char::from_text("a note"));
/// let mut bytes = write_mat73(&[("note", &note), ("trials", &trials)], WriteOptions::default())?;
///
/// // A struct array is asked for by name; a variable of another class is told apart from a broken file.
/// let mut file = Mat73File::open(Cursor::new(bytes.clone()))?;
/// assert!(matches!(file.struct_array("note"), Err(Mat73Error::WrongClass { found, .. }) if found == "char"));
///
/// // The class of the first sample matrix, overwritten: the second element still reads, the first names its path.
/// let class = bytes.windows(6).position(|w| w == b"double").expect("the class of the first matrix");
/// bytes[class..class + 6].copy_from_slice(b"triple");
///
/// let mut file = Mat73File::open(Cursor::new(bytes))?;
/// let mut trials = file.struct_array("trials")?.expect("the file holds it");
/// let error = trials.next_element().expect_err("the first element holds the unknown class");
///
/// assert!(matches!(&error, Mat73Error::Unsupported { path, .. } if path == "trials(1).samples"), "{error}");
/// assert!(trials.next_element()?.is_some(), "an error leaves the array usable for the next element");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, thiserror::Error)]
pub enum Mat73Error {
  /// The HDF5 layer failed.
  #[error(transparent)]
  Hdf5(#[from] Hdf5Error),
  /// The file is HDF5 but its header is not a MAT v7.3 header.
  #[error("not a MAT v7.3 file: its header reads {header:?}")]
  NotMat73 {
    /// The header's first characters.
    header: String,
  },
  /// A value this reader does not decode (complex, sparse, an object, a function handle).
  #[error("this reader does not decode the MATLAB value at {path}: {what}")]
  Unsupported {
    /// The MATLAB path, such as `sentenceData(3).word(2).rawEEG{1}`.
    path: String,
    /// What it is.
    what: String,
  },
  /// A value whose HDF5 objects do not hold together as MATLAB writes them.
  #[error("the MATLAB value at {path} is malformed: {what}")]
  Malformed {
    /// The MATLAB path.
    path: String,
    /// What is wrong.
    what: String,
  },
  /// A variable of the wrong class for the requested reader: the file is sound, the question was not.
  #[error("variable {name:?} is {found}, not a {expected}")]
  WrongClass {
    /// The variable.
    name: String,
    /// The class the caller asked for.
    expected: &'static str,
    /// The variable's `MATLAB_class` (`no class` for an object without one).
    found: String,
  },
}

impl Mat73Error {
  /// Prefixes the path of a value-level error with `segment` (`name`, `(3)`, `.field`, `{2}`), as it bubbles up.
  pub(super) fn within(mut self, segment: &str) -> Self {
    if let Self::Unsupported { path, .. } | Self::Malformed { path, .. } = &mut self {
      path.insert_str(0, segment);
    }

    self
  }
}

/// A result of the MAT v7.3 reader.
pub type Result<T> = std::result::Result<T, Mat73Error>;

/// A [`Mat73Error::Malformed`] at an empty path (filled in as the error bubbles up).
pub(super) fn malformed(what: impl Into<String>) -> Mat73Error {
  Mat73Error::Malformed {
    path: String::new(),
    what: what.into(),
  }
}

/// A [`Mat73Error::Unsupported`] at an empty path.
pub(super) fn unsupported(what: impl Into<String>) -> Mat73Error {
  Mat73Error::Unsupported {
    path: String::new(),
    what: what.into(),
  }
}
