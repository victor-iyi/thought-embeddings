//! Plain files hashed while they are written: any artifact file that is not an array or a blob.
//!
//! The store hashes every file a producer leaves in staging. A file written through [`write_file`] or [`FileWriter`]
//! is hashed on its way to disk instead, so the store does not read it back: the producer returns the [`FileEntry`]
//! to [`Store::get_or_create_prehashed`](crate::Store::get_or_create_prehashed), as it does for an array from
//! [`NpyWriter`](crate::NpyWriter) or a blob from [`BlobWriter`](crate::BlobWriter).

use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use crate::error::{StoreError, io as io_error};
use crate::hashing::{HashingWriter, create_file, write_parts};
use crate::manifest::{FileEntry, normalize};

/// Writes `bytes` as the artifact file `dir/relative` and returns its entry, hashed on the way.
///
/// Parent directories are created as needed. Nothing is buffered or copied; a large file is hashed on every core
/// while it is written. The file is not synced: the store syncs it when it publishes.
///
/// # Arguments
///
/// * `dir` - the directory the artifact's files live in: normally the staging directory a producer was given.
/// * `relative` - the file's path inside `dir`, as the manifest will list it; it must pass
///   [`Manifest::check_path`](crate::Manifest::check_path).
///
/// # Errors
///
/// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] if `relative` may not name an artifact file, and
/// [`StoreError::Io`] if the file cannot be created or written.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let entry = the_store::write_file(dir.path(), "meta/card.json", b"{}")?;
/// assert_eq!((entry.path.as_str(), entry.bytes), ("meta/card.json", 2));
/// assert_eq!(entry.blake3, the_store::Key::from(blake3::hash(b"{}")));
/// # Ok(())
/// # }
/// ```
pub fn write_file(dir: &Path, relative: &str, bytes: &[u8]) -> Result<FileEntry, StoreError> {
  let relative = normalize(relative)?;
  let (bytes, blake3) = write_parts(&dir.join(&relative), &[bytes])?;

  Ok(FileEntry {
    path: relative,
    bytes,
    blake3,
  })
}

/// Streams bytes into one artifact file, hashing them on their way to disk.
///
/// Implements [`Write`]; [`finish`](Self::finish) returns the file's [`FileEntry`]. The writer holds at most 1 MiB:
/// each full step is hashed on every core while it is written. A writer dropped without `finish` leaves a file that
/// may lack its last bytes; in staging, the store removes it.
///
/// # Examples
///
/// A producer hands the entries of the files it wrote this way to the store, which then does not read them back:
///
/// ```
/// use std::io::Write;
///
/// use the_store::{Determinism, FileWriter, Producer, Recipe, Store, write_file};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let recipe = Recipe::new("demo.report", Producer::built_in("doc-example", "1"));
///
/// let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
///   // Bytes that are already whole: one call.
///   let card = write_file(dir, "card.json", br#"{"subjects": 12}"#)?;
///
///   // Bytes that arrive in pieces: a writer.
///   let mut log = FileWriter::create(dir, "logs/steps.txt")?;
///
///   for step in 0..3 {
///     writeln!(log, "step {step}")?;
///   }
///
///   Ok(vec![card, log.finish()?])
/// })?;
///
/// assert_eq!(std::fs::read_to_string(artifact.path("logs/steps.txt")?)?, "step 0\nstep 1\nstep 2\n");
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
#[must_use = "the last bytes reach the file, and the entry exists, only once `finish` is called"]
pub struct FileWriter {
  /// The file, behind the writer that hashes what passes through.
  inner: HashingWriter<File>,
  /// Absolute path of the file, for error messages.
  path: PathBuf,
  /// The path relative to the artifact directory, `/`-separated, as the entry records it.
  relative: String,
}

impl FileWriter {
  /// Creates `dir/relative`, and any parent directories it needs, ready for streaming.
  ///
  /// # Arguments
  ///
  /// * `dir` - the directory the artifact's files live in: normally the staging directory a producer was given.
  /// * `relative` - the file's path inside `dir`, as the manifest will list it; it must pass
  ///   [`Manifest::check_path`](crate::Manifest::check_path).
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] if `relative` may not name an artifact file, and
  /// [`StoreError::Io`] if the file or its parent directories cannot be created.
  pub fn create(dir: &Path, relative: &str) -> Result<Self, StoreError> {
    let relative = normalize(relative)?;
    let path = dir.join(&relative);
    let inner = HashingWriter::new(create_file(&path)?);

    Ok(Self { inner, path, relative })
  }

  /// Writes the last bytes and returns the file's entry: its size and the BLAKE3 of its bytes.
  ///
  /// The file is flushed to the operating system, not synced; the store syncs it when it publishes.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the last bytes cannot be written, or an earlier write failed.
  pub fn finish(self) -> Result<FileEntry, StoreError> {
    let (_, bytes, blake3) = self.inner.finish().map_err(io_error(&self.path))?;

    Ok(FileEntry {
      path: self.relative,
      bytes,
      blake3,
    })
  }
}

impl Write for FileWriter {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    self.inner.write(buf)
  }

  fn flush(&mut self) -> io::Result<()> {
    self.inner.flush()
  }
}

#[cfg(test)]
mod tests;
