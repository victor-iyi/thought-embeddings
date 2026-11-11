//! Compressed blobs for cold data: zstd on the way out, hashed while written.
//!
//! A blob is one zstd frame in one artifact file. [`BlobWriter`] compresses what it is given and hashes the
//! *compressed* bytes as they reach the file, so [`BlobWriter::finish`] returns the [`FileEntry`] a producer hands to
//! [`Store::get_or_create_prehashed`](crate::Store::get_or_create_prehashed) without reading the file back. [`Blob`]
//! streams it back out.
//!
//! ```
//! use std::io::{Read, Write};
//!
//! use the_store::{Blob, BlobWriter};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let dir = tempfile::tempdir()?;
//! let mut writer = BlobWriter::create(dir.path(), "cold/tables.zst")?;
//! writer.write_all(&b"row; ".repeat(1000))?;
//! let entry = writer.finish()?;
//! assert_eq!(entry.path, "cold/tables.zst");
//! assert!(entry.bytes < 5000, "repetitive bytes compress");
//!
//! let mut back = Vec::new();
//! Blob::open(dir.path().join("cold/tables.zst"))?.read_to_end(&mut back)?;
//! assert_eq!(back, b"row; ".repeat(1000));
//! # Ok(())
//! # }
//! ```

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::error::{StoreError, io};
use crate::hashing::HashingWriter;
use crate::manifest::{FileEntry, normalize};

// Level 3 is zstd's default: most of the ratio of higher levels at several hundred MB/s, which keeps cold-data
// writes off the critical path.
/// The zstd compression level every blob is written at.
///
/// Part of a blob's bytes, so of its hash: changing it changes every blob's [`FileEntry::blake3`].
pub const BLOB_LEVEL: i32 = 3;

/// Bytes the file buffer gathers before each write to disk.
const FILE_BUFFER: usize = 1 << 20;

/// Streams bytes into one artifact file as a single zstd frame, hashing the compressed bytes on their way to disk.
///
/// Implements [`Write`]; [`finish`](Self::finish) ends the frame and returns the file's [`FileEntry`]. A writer
/// dropped without `finish` leaves a truncated frame behind, which is harmless in staging (the store removes staging
/// that is not published) but is not a valid blob.
///
/// # Examples
///
/// ```
/// use std::io::Write;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let mut writer = the_store::BlobWriter::create(dir.path(), "a.zst")?;
/// writer.write_all(b"cold data")?;
/// let entry = writer.finish()?;
/// assert_eq!(entry.bytes, std::fs::metadata(dir.path().join("a.zst"))?.len());
/// # Ok(())
/// # }
/// ```
pub struct BlobWriter {
  /// The zstd encoder, writing through a hashing writer into the buffered file.
  encoder: zstd::stream::write::Encoder<'static, HashingWriter<BufWriter<File>>>,
  /// Absolute path of the file, for error messages.
  path: PathBuf,
  /// The path relative to the artifact directory, `/`-separated, as the entry records it.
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
  /// Creates `dir/relative`, and any parent directories it needs, ready for streaming.
  ///
  /// # Arguments
  ///
  /// * `dir` - the directory the artifact's files live in: normally the staging directory a producer was given.
  /// * `relative` - the file's path inside `dir`, written as the manifest will list it (for example
  ///   `fields/fields.zst`); it must pass [`Manifest::check_path`](crate::Manifest::check_path).
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] if `relative` may not name an artifact file, and
  /// [`StoreError::Io`] if the file or its parent directories cannot be created.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// assert!(the_store::BlobWriter::create(dir.path(), "../escape.zst").is_err());
  /// the_store::BlobWriter::create(dir.path(), "nested/ok.zst")?.finish()?;
  /// assert!(dir.path().join("nested/ok.zst").is_file());
  /// # Ok(())
  /// # }
  /// ```
  pub fn create(dir: &Path, relative: &str) -> Result<Self, StoreError> {
    let relative = normalize(relative)?;
    let path = dir.join(&relative);

    if let Some(parent) = path.parent() {
      fs::create_dir_all(parent).map_err(io(parent))?;
    }

    let file = BufWriter::with_capacity(FILE_BUFFER, File::create(&path).map_err(io(&path))?);
    let encoder = zstd::stream::write::Encoder::new(HashingWriter::new(file), BLOB_LEVEL).map_err(io(&path))?;

    Ok(Self {
      encoder,
      path,
      relative,
    })
  }

  /// Ends the frame, flushes the file and returns its entry: the size and BLAKE3 of the compressed bytes on disk.
  ///
  /// The file is flushed to the operating system, not synced; the store syncs it with the rest of the artifact when
  /// it publishes.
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

/// A streaming, decompressing reader over a blob written by [`BlobWriter`] (or any zstd file).
///
/// Implements [`Read`]: bytes come out decompressed. Malformed input is reported by the read that meets it, as an
/// [`io::Error`].
pub struct Blob(
  /// The zstd decoder over the buffered file.
  zstd::stream::read::Decoder<'static, BufReader<File>>,
);

impl std::fmt::Debug for Blob {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Blob").finish_non_exhaustive()
  }
}

impl Blob {
  /// Opens a blob for streaming decompression.
  ///
  /// Nothing is read yet: a file that is not zstd opens, and the first read from it fails.
  ///
  /// # Arguments
  ///
  /// * `path` - the blob's path, typically from [`Artifact::path`](crate::Artifact::path).
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened or the decoder cannot be set up.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Read;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// std::fs::write(dir.path().join("plain.txt"), b"not zstd")?;
  /// let mut blob = the_store::Blob::open(dir.path().join("plain.txt"))?;
  /// assert!(blob.read_to_end(&mut Vec::new()).is_err(), "the read finds it is not zstd");
  /// # Ok(())
  /// # }
  /// ```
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

#[cfg(test)]
mod tests {
  use super::*;

  type TestResult = Result<(), Box<dyn std::error::Error>>;

  #[test]
  fn an_empty_blob_is_a_valid_frame_that_reads_back_empty() -> TestResult {
    let dir = tempfile::tempdir()?;
    let entry = BlobWriter::create(dir.path(), "empty.zst")?.finish()?;

    assert!(entry.bytes > 0, "even an empty frame has a header");

    assert_eq!(
      entry.blake3,
      crate::Key::from(blake3::hash(&fs::read(dir.path().join("empty.zst"))?))
    );

    let mut back = Vec::new();
    Blob::open(dir.path().join("empty.zst"))?.read_to_end(&mut back)?;

    assert_eq!(back, b"");

    Ok(())
  }

  #[test]
  fn a_flush_mid_stream_leaves_one_readable_frame_and_an_exact_entry() -> TestResult {
    let dir = tempfile::tempdir()?;
    let mut writer = BlobWriter::create(dir.path(), "flushed.zst")?;
    writer.write_all(b"first half, ")?;
    writer.flush()?;
    writer.write_all(b"second half")?;

    let entry = writer.finish()?;
    let on_disk = fs::read(dir.path().join("flushed.zst"))?;

    assert_eq!(entry.bytes, on_disk.len() as u64);
    assert_eq!(entry.blake3, crate::Key::from(blake3::hash(&on_disk)));

    let mut back = String::new();
    Blob::open(dir.path().join("flushed.zst"))?.read_to_string(&mut back)?;

    assert_eq!(back, "first half, second half");

    Ok(())
  }

  #[test]
  fn refused_paths_and_missing_files_are_typed_errors() -> TestResult {
    let dir = tempfile::tempdir()?;

    assert!(matches!(
      BlobWriter::create(dir.path(), "/abs.zst"),
      Err(StoreError::InvalidPath(_))
    ));

    assert!(matches!(
      BlobWriter::create(dir.path(), "x/.DS_Store"),
      Err(StoreError::ReservedPath(_))
    ));

    // A file where a parent directory should be.
    fs::write(dir.path().join("taken"), b"")?;

    assert!(matches!(
      BlobWriter::create(dir.path(), "taken/inner.zst"),
      Err(StoreError::Io { .. })
    ));

    assert!(matches!(
      Blob::open(dir.path().join("missing.zst")),
      Err(StoreError::Io { .. })
    ));

    Ok(())
  }

  #[test]
  fn debug_output_names_the_file_and_nothing_else() -> TestResult {
    let dir = tempfile::tempdir()?;
    let writer = BlobWriter::create(dir.path(), "dbg.zst")?;
    let shown = format!("{writer:?}");

    assert!(shown.starts_with("BlobWriter") && shown.contains("dbg.zst"), "{shown}");

    writer.finish()?;
    assert_eq!(format!("{:?}", Blob::open(dir.path().join("dbg.zst"))?), "Blob { .. }");

    Ok(())
  }
}
