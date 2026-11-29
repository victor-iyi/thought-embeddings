//! Errors of the HDF5 reader, each with the absolute file offset it occurred at.
//!
//! # Examples
//!
//! ```
//! use std::io::Cursor;
//!
//! use the_adapter::hdf5::{Hdf5Error, Hdf5File};
//!
//! let error = Hdf5File::open(Cursor::new(vec![0_u8; 64])).err().expect("64 zero bytes are no HDF5 file");
//! assert!(matches!(error, Hdf5Error::NotHdf5 { .. }));
//! ```

use std::io;

/// What went wrong reading an HDF5 file.
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::hdf5::Hdf5File;
///
/// let error = Hdf5File::open(Cursor::new(vec![0_u8; 64])).err().expect("64 zero bytes are no HDF5 file");
/// assert_eq!(error.to_string(), "not an HDF5 file: no superblock signature in its first 64 bytes");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum Hdf5Error {
  /// The input could not be read or ended early.
  #[error("cannot read the HDF5 file at byte {offset}")]
  Io {
    /// The absolute file offset of the read.
    offset: u64,
    /// The underlying error.
    source: io::Error,
  },
  /// No superblock signature at any offset HDF5 allows (0, 512, 1024, ...).
  #[error("not an HDF5 file: no superblock signature in its first {searched} bytes")]
  NotHdf5 {
    /// How far the search went.
    searched: u64,
  },
  /// A structure is inconsistent: a bad signature, a length past its block, a reference out of the file.
  #[error("the HDF5 file is malformed at byte {offset}: {what}")]
  Malformed {
    /// The absolute file offset of the structure.
    offset: u64,
    /// What is wrong.
    what: String,
  },
  /// A well-formed feature this reader does not decode.
  ///
  /// Examples: a newer object header, a filter other than deflate and shuffle, a big-endian or non-IEEE number, a
  /// region reference.
  #[error("this reader does not decode the HDF5 feature at byte {offset}: {what}")]
  Unsupported {
    /// The absolute file offset of the structure.
    offset: u64,
    /// The feature.
    what: String,
  },
}

impl Hdf5Error {
  /// A [`Hdf5Error::Malformed`] at `offset`.
  pub(crate) fn malformed(offset: u64, what: impl Into<String>) -> Self {
    Self::Malformed {
      offset,
      what: what.into(),
    }
  }

  /// A [`Hdf5Error::Unsupported`] at `offset`.
  pub(crate) fn unsupported(offset: u64, what: impl Into<String>) -> Self {
    Self::Unsupported {
      offset,
      what: what.into(),
    }
  }
}

/// A result of the HDF5 reader.
pub type Result<T> = std::result::Result<T, Hdf5Error>;
