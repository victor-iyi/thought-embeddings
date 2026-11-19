//! NPY arrays: streamed out with their hash computed on the way, mapped back in without a copy.
//!
//! Files are NPY v1.0, little-endian, C order, with the data starting at 4,096 bytes (a page on x86-64, a quarter of
//! one on Apple silicon; `numpy.load` accepts any header padded to a multiple of 64). Python reads them with
//! `numpy.load(path, mmap_mode='r')` alone.
//!
//! [`NpyWriter`] streams rows out and hashes them on the way, so its [`FileEntry`](crate::FileEntry) needs no
//! reread; [`Npy`] maps a file back and hands out its elements as a slice without copying, or as rows through
//! [`Npy::rows`] and [`NpyTable`]. [`NpyDtype`] ties each supported Rust element type to its [`Dtype`].

mod dtype;
mod header;
mod reader;
mod writer;

use std::path::Path;

pub use dtype::{Bool, Dtype, NpyDtype};
pub use reader::{Npy, NpyTable};
pub use writer::{NpyWriter, npy_bytes};

use crate::error::StoreError;

#[cfg(target_endian = "big")]
compile_error!("NPY arrays are written and read by casting native memory, which is little-endian only");

/// The six bytes every NPY file starts with.
const MAGIC: &[u8; 6] = b"\x93NUMPY";

/// Bytes before the header text in a v1.0 file: magic, version, and a `u16` header length.
const PREAMBLE_V1: usize = 10;

/// Bytes before the header text in a v2.0 or v3.0 file: magic, version, and a `u32` header length.
const PREAMBLE_V2: usize = 12;

/// A [`StoreError::Npy`] for the file `path`, with what is wrong with it as a short phrase.
fn npy_error(path: &Path, reason: impl Into<String>) -> StoreError {
  StoreError::Npy {
    path: path.to_path_buf(),
    reason: reason.into(),
  }
}

#[cfg(test)]
mod tests;
