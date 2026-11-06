//! Compressed blobs for cold data: zstd on the way out, hashed while written.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::error::{StoreError, io};
use crate::hashing::HashingWriter;
use crate::manifest::{FileEntry, normalize};

// Level 3 is zstd's default: most of the ratio of higher levels at several hundred MB/s, which keeps cold-data
// writes off the critical path.
/// The zstd level blobs are written at.
pub const BLOB_LEVEL: i32 = 3;

/// Streams bytes into `dir/relative` as one zstd frame; [`finish`](Self::finish) returns the file's entry.
pub struct BlobWriter {
  encoder: zstd::stream::write::Encoder<'static, HashingWriter<BufWriter<File>>>,
  path: PathBuf,
  relative: String,
}

impl std::fmt::Debug for BlobWriter {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("BlobWriter")
      .field("path", &self.path)
      .finish_non_exhaustive()
  }
}

impl BlobWriter {
  /// Creates `dir/relative` (and its parent directories).
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] if `relative` may not name an artifact file, and
  /// [`StoreError::Io`] if the file or its parent directories cannot be created.
  pub fn create(dir: &Path, relative: &str) -> Result<Self, StoreError> {
    let relative = normalize(relative)?;
    let path = dir.join(&relative);
    if let Some(parent) = path.parent() {
      fs::create_dir_all(parent).map_err(io(parent))?;
    }
    let file = BufWriter::with_capacity(1 << 20, File::create(&path).map_err(io(&path))?);
    let encoder = zstd::stream::write::Encoder::new(HashingWriter::new(file), BLOB_LEVEL).map_err(io(&path))?;
    Ok(Self {
      encoder,
      path,
      relative,
    })
  }

  /// Ends the frame, flushes, and returns the entry of the compressed file, hashed while written.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if ending the frame or flushing the file fails.
  pub fn finish(self) -> Result<FileEntry, StoreError> {
    let path = self.path;
    let hashing = self.encoder.finish().map_err(io(&path))?;
    let (mut file, bytes, blake3) = hashing.finish();
    file.flush().map_err(io(&path))?;
    Ok(FileEntry {
      path: self.relative,
      bytes,
      blake3,
    })
  }
}

impl Write for BlobWriter {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    self.encoder.write(buf)
  }

  fn flush(&mut self) -> io::Result<()> {
    self.encoder.flush()
  }
}

/// A decompressing reader over a blob.
pub struct Blob(zstd::stream::read::Decoder<'static, BufReader<File>>);

impl std::fmt::Debug for Blob {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Blob").finish_non_exhaustive()
  }
}

impl Blob {
  /// Opens a blob for streaming decompression.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened or does not start a zstd frame.
  pub fn open(path: impl AsRef<Path>) -> Result<Self, StoreError> {
    let path = path.as_ref();
    let file = File::open(path).map_err(io(path))?;
    Ok(Self(zstd::stream::read::Decoder::new(file).map_err(io(path))?))
  }
}

impl Read for Blob {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    self.0.read(buf)
  }
}
