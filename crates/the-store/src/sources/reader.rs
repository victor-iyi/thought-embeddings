//! [`SourceReader`]: one pass over a source file that serves a parser and fingerprints the file.

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

use super::{Entry, Identity};
use crate::error::{StoreError, io as io_error};
use crate::hashing::{hash_into, hash_rest};
use crate::key::Key;
use crate::store::Store;

// Bytes are hashed as the reader first passes them, in order; a seek ahead leaves a gap that `finish` reads and
// hashes, and a seek back re-reads bytes already hashed without hashing them again. A parser that reads its file
// front to back therefore reads every byte from disk once.
/// A source file read once for two purposes: the caller's parse and its content fingerprint.
///
/// Implements [`Read`] and [`Seek`]; [`finish`](Self::finish) hashes anything the caller skipped, checks the file did
/// not change, caches the fingerprint and returns it. Made by [`Store::open_source`].
///
/// # Examples
///
/// ```
/// use std::io::{Read, Seek, SeekFrom};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// let path = root.path().join("source.bin");
/// std::fs::write(&path, b"header....body")?;
///
/// let mut reader = store.open_source(&path)?;
/// assert_eq!(reader.len(), 14);
///
/// // The parser reads what it needs, in whatever order it needs it.
/// let mut header = [0_u8; 6];
/// reader.read_exact(&mut header)?;
/// reader.seek(SeekFrom::Start(10))?; // skip ahead; `finish` hashes the gap
///
/// // The fingerprint is of the whole file, and is cached: asking again reads nothing.
/// let key = reader.finish()?;
/// assert_eq!(key, the_store::Key::from(blake3::hash(b"header....body")));
/// assert_eq!(store.cached_fingerprint(&path)?, Some(key));
/// # Ok(())
/// # }
/// ```
#[must_use = "the fingerprint is computed and cached only by `finish`"]
pub struct SourceReader {
  /// The store whose cache records the fingerprint.
  store: Store,
  /// The open source file.
  file: File,
  /// The source's cache entry.
  entry: Entry,
  /// The file's identity when it was opened; `finish` refuses a file that no longer matches it.
  before: Identity,
  /// The file offset the next read starts at.
  position: u64,
  /// Bytes `[0, hashed)` are in `hasher`; every hashed byte was hashed once, in order.
  pub(super) hashed: u64,
  /// BLAKE3 state over the first `hashed` bytes.
  hasher: blake3::Hasher,
}

impl Store {
  /// Opens a source for one pass that both reads and fingerprints it: see [`SourceReader`].
  ///
  /// A parser that reads the file front to back through the reader reads every byte from disk once. Without it,
  /// the file is read twice: once by [`Store::fingerprint`] and once by the parser.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened.
  pub fn open_source(&self, path: impl AsRef<Path>) -> Result<SourceReader, StoreError> {
    let entry = Self::entry(path.as_ref())?;
    let file = File::open(&entry.canonical).map_err(io_error(&entry.canonical))?;
    tracing::trace!(target: crate::READS, path = %path.as_ref().display(), "opening a source");
    let before = Identity::of(&file.metadata().map_err(io_error(&entry.canonical))?);

    Ok(SourceReader {
      store: self.clone(),
      file,
      entry,
      before,
      position: 0,
      hashed: 0,
      hasher: blake3::Hasher::new(),
    })
  }
}

impl SourceReader {
  /// The file's size in bytes when it was opened.
  #[must_use]
  pub fn len(&self) -> u64 {
    self.before.bytes
  }

  /// Whether the file was empty when it was opened.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.before.bytes == 0
  }

  /// The file's canonical path: absolute, symbolic links resolved.
  #[must_use]
  pub fn path(&self) -> &Path {
    &self.entry.canonical
  }

  /// Hashes whatever the caller never read, checks the file did not change, caches and returns the fingerprint.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the rest cannot be read or the cache written, and [`StoreError::SourceChanged`] if the
  /// file changed while it was open.
  pub fn finish(mut self) -> Result<Key, StoreError> {
    let path = &self.entry.canonical;

    if self.hashed < self.before.bytes {
      self.file.seek(SeekFrom::Start(self.hashed)).map_err(io_error(path))?;

      self.hashed += hash_rest(&mut self.file, path, self.hashed, self.before.bytes, &mut self.hasher)?;
    }

    let after = Identity::of(&fs::metadata(path).map_err(io_error(path))?);

    if after != self.before || self.hashed != self.before.bytes {
      return Err(StoreError::SourceChanged(self.entry.canonical));
    }

    let blake3 = Key::from(self.hasher.finalize());
    self.store.remember(&self.entry, self.before, blake3)?;

    Ok(blake3)
  }
}

impl Read for SourceReader {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    let read = self.file.read(buf)?;
    let end = self.position + read as u64;

    if self.position <= self.hashed && self.hashed < end {
      // Bounded by `read`, so the offset fits in usize.
      let from = usize::try_from(self.hashed - self.position).unwrap_or(read);
      hash_into(&mut self.hasher, &buf[from..read]);
      self.hashed = end;
    }

    self.position = end;

    Ok(read)
  }
}

impl Seek for SourceReader {
  fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
    self.position = self.file.seek(to)?;

    Ok(self.position)
  }
}
