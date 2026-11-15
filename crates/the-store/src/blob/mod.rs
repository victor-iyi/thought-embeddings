//! Compressed blobs for cold data: zstd on the way out, hashed while written.
//!
//! A blob is one zstd frame in one artifact file. [`BlobWriter`] compresses what it is given and hashes the
//! *compressed* bytes as they reach the file, so [`BlobWriter::finish`] returns the [`FileEntry`] a producer hands to
//! [`Store::get_or_create_prehashed`](crate::Store::get_or_create_prehashed) without reading the file back. [`Blob`]
//! streams it back out.

use std::fs::File;
use std::io::{self, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use crate::error::{StoreError, io};
use crate::hashing::{HashingWriter, create_file};
use crate::manifest::{FileEntry, normalize};

// Level 3 is zstd's default: most of the ratio of the higher levels for a fraction of their time, which keeps
// cold-data writes off the critical path.
/// The zstd compression level every blob is written at.
///
/// Part of a blob's bytes, so of its hash: changing it changes every blob's [`FileEntry::blake3`].
pub const BLOB_LEVEL: i32 = 3;

// The frame's bytes depend on the bytes written and on the flushes asked for, never on how the bytes were split
// across `write` calls, so a producer may write in whatever pieces it has.
/// Streams bytes into one artifact file as a single zstd frame, hashing the compressed bytes on their way to disk.
///
/// Implements [`Write`]; [`finish`](Self::finish) ends the frame and returns the file's [`FileEntry`]. Compression
/// runs on the calling thread; each full 1 MiB of compressed bytes is then hashed on every core while it is written.
/// A writer dropped without `finish` leaves a truncated frame behind, which is harmless in staging (the store
/// removes staging that is not published) but is not a valid blob.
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
#[must_use = "a blob is a whole frame, with an entry, only once `finish` is called"]
pub struct BlobWriter {
  /// The zstd encoder, writing through a hashing writer (the only buffer) into the file.
  encoder: zstd::stream::write::Encoder<'static, HashingWriter<File>>,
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

    let file = HashingWriter::new(create_file(&path)?);
    let encoder = zstd::stream::write::Encoder::new(file, BLOB_LEVEL).map_err(io(&path))?;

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
    let (_, bytes, blake3) = hashing.finish().map_err(io(&path))?;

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
/// [`io::Error`]. To read a whole blob of a known size in one call, use [`Blob::read_exact_len`].
///
/// # Examples
///
/// ```
/// use std::io::{Read, Write};
///
/// use the_store::{Blob, BlobWriter};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let mut writer = BlobWriter::create(dir.path(), "cold/tables.zst")?;
/// writer.write_all(&b"row; ".repeat(1000))?;
/// let entry = writer.finish()?;
/// assert!(entry.bytes < 5000, "repetitive bytes compress");
///
/// // Read it back a piece at a time: the whole blob is never in memory.
/// let mut blob = Blob::open(dir.path().join("cold/tables.zst"))?;
/// let mut piece = [0_u8; 5];
/// let mut rows = 0;
///
/// while blob.read_exact(&mut piece).is_ok() {
///   assert_eq!(&piece, b"row; ");
///   rows += 1;
/// }
///
/// assert_eq!(rows, 1000);
/// # Ok(())
/// # }
/// ```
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
  /// The path usually comes from [`Artifact::path`](crate::Artifact::path). Nothing is read yet: a file that is not
  /// zstd opens, and the first read from it fails.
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

  // One allocation of exactly `len` bytes: a reader that grows a buffer by doubling leaves up to a second blob of
  // allocator memory behind.
  /// Decompresses a whole blob that must hold exactly `len` bytes, into one buffer of that size.
  ///
  /// Use it when the decompressed size is recorded elsewhere (in a table of the same artifact, say).
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened or is not zstd; with the kind
  /// [`UnexpectedEof`](io::ErrorKind::UnexpectedEof) if it holds fewer than `len` bytes, and
  /// [`InvalidData`](io::ErrorKind::InvalidData) if it holds more.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Write;
  ///
  /// use the_store::{Blob, BlobWriter, StoreError};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let dir = tempfile::tempdir()?;
  /// let mut writer = BlobWriter::create(dir.path(), "frame.zst")?;
  /// writer.write_all(b"twelve bytes")?;
  /// writer.finish()?;
  ///
  /// let path = dir.path().join("frame.zst");
  /// assert_eq!(Blob::read_exact_len(&path, 12)?, b"twelve bytes");
  /// assert!(matches!(Blob::read_exact_len(&path, 11), Err(StoreError::Io { .. })), "one byte too many");
  /// assert!(matches!(Blob::read_exact_len(&path, 13), Err(StoreError::Io { .. })), "one byte short");
  /// # Ok(())
  /// # }
  /// ```
  pub fn read_exact_len(path: impl AsRef<Path>, len: usize) -> Result<Vec<u8>, StoreError> {
    let path = path.as_ref();
    let mut blob = Self::open(path)?;
    let mut bytes = vec![0_u8; len];
    blob.read_exact(&mut bytes).map_err(io(path))?;

    if blob.read(&mut [0]).map_err(io(path))? != 0 {
      let longer = io::Error::new(
        io::ErrorKind::InvalidData,
        format!("the blob holds more than {len} bytes"),
      );

      return Err(io(path)(longer));
    }

    Ok(bytes)
  }
}

impl Read for Blob {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    self.0.read(buf)
  }
}

#[cfg(test)]
mod tests;
