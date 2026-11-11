//! Content fingerprints of source files outside the store, cached by a stamp so an unchanged file is hashed once.
//!
//! The cache lives in `<root>/sources/`: it is local to the machine (paths and inodes mean nothing elsewhere), never
//! published to a remote tier and never collected as an artifact.
//!
//! Three ways in: [`Store::fingerprint`] hashes a file (or returns the cached hash), [`Store::open_source`] hashes it
//! in the same pass a parser reads it, and [`Store::remember_fingerprint`] records a hash computed while the file was
//! being written (a download). A source's fingerprint is what a recipe takes as the input standing for that file.
//!
//! ```
//! use the_store::{Key, Store};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//! let source = root.path().join("subject.mat");
//! std::fs::write(&source, b"raw recording")?;
//! assert_eq!(store.cached_fingerprint(&source)?, None);
//! assert_eq!(store.fingerprint(&source)?, Key::from(blake3::hash(b"raw recording")));
//! assert!(store.cached_fingerprint(&source)?.is_some(), "the second call reads nothing");
//! # Ok(())
//! # }
//! ```

use std::fs::{self, File, Metadata};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::error::{StoreError, io, json};
use crate::key::Key;
use crate::manifest::{SOURCE_CHUNK, hash_source};
use crate::store::{Store, unique_name};

/// Name of the source-fingerprint cache directory under the store root: one `<id>.json` per source, where the id is
/// the BLAKE3 of the source's canonical path.
pub(crate) const SOURCES: &str = "sources";

/// What identifies one version of a file on this machine, short of reading it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Identity {
  /// Size in bytes.
  pub(crate) bytes: u64,
  /// Modification time, nanoseconds since the Unix epoch; 0 when the platform cannot say.
  pub(crate) mtime_ns: u128,
  /// Change time: user code cannot set it, so a rewrite that restores the modification time still shows.
  pub(crate) ctime_ns: i128,
  /// Inode number (Unix; 0 elsewhere): a file replaced by rename gets a new one.
  pub(crate) inode: u64,
  /// Device number (Unix; 0 elsewhere): with the inode, names the file on this machine.
  pub(crate) dev: u64,
}

impl Identity {
  /// The identity `meta` describes.
  ///
  /// # Arguments
  ///
  /// * `meta` - the file's metadata, from [`fs::metadata`] or an open file (symbolic links already followed).
  pub(crate) fn of(meta: &Metadata) -> Self {
    let mtime_ns = meta
      .modified()
      .ok()
      .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
      .map_or(0, |d| d.as_nanos());

    #[cfg(unix)]
    let (ctime_ns, inode, dev) = {
      use std::os::unix::fs::MetadataExt;

      (
        i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
        meta.ino(),
        meta.dev(),
      )
    };

    #[cfg(not(unix))]
    let (ctime_ns, inode, dev) = (0, 0, 0);

    Self {
      bytes: meta.len(),
      mtime_ns,
      ctime_ns,
      inode,
      dev,
    }
  }
}

/// One cached fingerprint, as stored in `sources/<id>.json`.
#[derive(Debug, Serialize, Deserialize)]
struct Fingerprint {
  /// The source's canonical path; checked on read, so an id collision can never return another file's hash.
  path: String,
  /// The source's identity when it was hashed.
  identity: Identity,
  /// The BLAKE3 of the source's bytes.
  blake3: Key,
}

/// Where a source's cache entry lives, and the path it records.
struct Entry {
  /// The source's canonical path: symbolic links resolved, absolute.
  canonical: PathBuf,
  /// `canonical` as text, the form the cache records.
  shown: String,
  /// BLAKE3 of the canonical path's bytes: the cache entry's file name.
  id: Key,
}

impl Store {
  /// The cache entry for `path`.
  ///
  /// # Arguments
  ///
  /// * `path` - the source, by any name: relative, through a symbolic link, or canonical.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the path cannot be canonicalised (it does not exist, say).
  fn entry(path: &Path) -> Result<Entry, StoreError> {
    let canonical = fs::canonicalize(path).map_err(io(path))?;
    let id = Key::from(blake3::hash(canonical.as_os_str().as_encoded_bytes()));
    let shown = canonical.to_string_lossy().into_owned();

    Ok(Entry { canonical, shown, id })
  }

  /// The cached hash of `entry`, if the cache holds one recorded for exactly `identity`; an unreadable cache file
  /// counts as no entry.
  ///
  /// # Arguments
  ///
  /// * `entry` - the source's cache entry.
  /// * `identity` - the source's identity now.
  fn cached(&self, entry: &Entry, identity: Identity) -> Option<Key> {
    let cache = self.root().join(SOURCES).join(format!("{}.json", entry.id));
    let text = fs::read(cache).ok()?;
    let cached = serde_json::from_slice::<Fingerprint>(&text).ok()?;

    (cached.identity == identity && cached.path == entry.shown).then_some(cached.blake3)
  }

  /// Records `blake3` as the hash of `entry` at `identity`, replacing any earlier record atomically.
  ///
  /// # Arguments
  ///
  /// * `entry` - the source's cache entry.
  /// * `identity` - the source's identity when it was hashed.
  /// * `blake3` - the hash of its bytes.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the cache directory or the record cannot be written, and [`StoreError::Json`] if the
  /// record cannot be serialised.
  fn remember(&self, entry: &Entry, identity: Identity, blake3: Key) -> Result<(), StoreError> {
    let cache_dir = self.root().join(SOURCES);
    let cache = cache_dir.join(format!("{}.json", entry.id));

    let record = Fingerprint {
      path: entry.shown.clone(),
      identity,
      blake3,
    };

    fs::create_dir_all(&cache_dir).map_err(io(&cache_dir))?;

    // Written aside and renamed, so a concurrent reader sees the old entry or the new one, never half of one.
    let partial = cache_dir.join(format!("{}.partial", unique_name(&entry.id)));
    let text = serde_json::to_vec(&record).map_err(json(&partial))?;
    fs::write(&partial, text).map_err(io(&partial))?;
    fs::rename(&partial, &cache).map_err(io(&cache))?;

    Ok(())
  }

  // Cached by the file's canonical path, size, modification and change times, inode and device, so a file whose stamp
  // is unchanged is not read again. Read with buffered I/O, never mapped: another program owns the file.
  /// BLAKE3 of a source file's bytes, hashed once per version; [`StoreError::SourceChanged`] if it changes mid-hash.
  ///
  /// # Arguments
  ///
  /// * `path` - the source file; any name for it (a symbolic link, a relative path) shares one cache entry.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be read, and [`StoreError::SourceChanged`] if it changed while it was
  /// being hashed.
  pub fn fingerprint(&self, path: impl AsRef<Path>) -> Result<Key, StoreError> {
    let entry = Self::entry(path.as_ref())?;
    let before = Identity::of(&fs::metadata(&entry.canonical).map_err(io(&entry.canonical))?);

    if let Some(blake3) = self.cached(&entry, before) {
      return Ok(blake3);
    }

    let started = std::time::Instant::now();
    let (_, blake3) = hash_source(&entry.canonical)?;
    let after = Identity::of(&fs::metadata(&entry.canonical).map_err(io(&entry.canonical))?);

    if after != before {
      return Err(StoreError::SourceChanged(entry.canonical));
    }

    tracing::debug!(path = %entry.shown, bytes = before.bytes, ms = started.elapsed().as_millis(), "fingerprinted a source");
    self.remember(&entry, before, blake3)?;

    Ok(blake3)
  }

  /// The fingerprint of a source if its stamp is unchanged since it was last hashed; never reads the file.
  ///
  /// # Arguments
  ///
  /// * `path` - the source file.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be found or its metadata read.
  pub fn cached_fingerprint(&self, path: impl AsRef<Path>) -> Result<Option<Key>, StoreError> {
    let entry = Self::entry(path.as_ref())?;
    let identity = Identity::of(&fs::metadata(&entry.canonical).map_err(io(&entry.canonical))?);

    Ok(self.cached(&entry, identity))
  }

  /// Opens a source for one pass that both reads and fingerprints it: see [`SourceReader`].
  ///
  /// # Arguments
  ///
  /// * `path` - the source file.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened.
  pub fn open_source(&self, path: impl AsRef<Path>) -> Result<SourceReader, StoreError> {
    let entry = Self::entry(path.as_ref())?;
    let file = File::open(&entry.canonical).map_err(io(&entry.canonical))?;
    let before = Identity::of(&file.metadata().map_err(io(&entry.canonical))?);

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

  /// Records a fingerprint computed while the file was written (a download), so it is never read to be hashed.
  ///
  /// `before` must be the file's metadata when its last byte was written and hashed.
  ///
  /// # Arguments
  ///
  /// * `path` - the file just written.
  /// * `before` - its metadata taken right after the last byte was written and hashed (and the file flushed).
  /// * `blake3` - the hash of every byte written, in order.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file's metadata cannot be read or the cache written, and
  /// [`StoreError::SourceChanged`] if the file changed since `before`.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Write;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// let path = root.path().join("download.bin");
  /// let mut file = std::fs::File::create(&path)?;
  /// let mut hasher = blake3::Hasher::new();
  /// for piece in [&b"first "[..], b"second"] {
  ///   file.write_all(piece)?;
  ///   hasher.update(piece);
  /// }
  /// file.flush()?;
  /// let key = the_store::Key::from(hasher.finalize());
  /// store.remember_fingerprint(&path, &file.metadata()?, key)?;
  /// assert_eq!(store.cached_fingerprint(&path)?, Some(key));
  /// # Ok(())
  /// # }
  /// ```
  pub fn remember_fingerprint(&self, path: impl AsRef<Path>, before: &Metadata, blake3: Key) -> Result<(), StoreError> {
    let entry = Self::entry(path.as_ref())?;
    let identity = Identity::of(before);

    if Identity::of(&fs::metadata(&entry.canonical).map_err(io(&entry.canonical))?) != identity {
      return Err(StoreError::SourceChanged(entry.canonical));
    }

    self.remember(&entry, identity, blake3)
  }
}

// Bytes are hashed as the reader first passes them, in order; a seek ahead leaves a gap that `finish` reads and
// hashes, and a seek back re-reads bytes already hashed without hashing them again. A parser that reads its file
// front to back therefore reads every byte from disk once.
/// A source file read once for two purposes: the caller's parse and its content fingerprint.
///
/// Implements [`Read`] and [`Seek`]; [`finish`](Self::finish) hashes anything the caller skipped, checks the file did
/// not change, caches the fingerprint and returns it.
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
/// let mut reader = store.open_source(&path)?;
/// let mut header = [0_u8; 6];
/// reader.read_exact(&mut header)?;
/// reader.seek(SeekFrom::Start(10))?; // skip ahead; `finish` hashes the gap
/// let key = reader.finish()?;
/// assert_eq!(key, the_store::Key::from(blake3::hash(b"header....body")));
/// # Ok(())
/// # }
/// ```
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
  hashed: u64,
  /// BLAKE3 state over the first `hashed` bytes.
  hasher: blake3::Hasher,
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
    let path = self.entry.canonical.clone();

    if self.hashed < self.before.bytes {
      self.file.seek(SeekFrom::Start(self.hashed)).map_err(io(&path))?;

      let mut buffer = vec![0_u8; SOURCE_CHUNK];

      loop {
        let read = match self.file.read(&mut buffer) {
          Ok(0) => break,
          Ok(read) => read,
          Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
          Err(source) => return Err(StoreError::Io { path, source }),
        };

        self.hasher.update_rayon(&buffer[..read]);
        self.hashed += read as u64;
      }
    }

    let after = Identity::of(&fs::metadata(&path).map_err(io(&path))?);

    if after != self.before || self.hashed != self.before.bytes {
      return Err(StoreError::SourceChanged(path));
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
      let fresh = &buf[from..read];

      if fresh.len() >= 1 << 20 {
        self.hasher.update_rayon(fresh);
      } else {
        self.hasher.update(fresh);
      }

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

#[cfg(test)]
mod tests {
  use std::io::{Read, Seek, SeekFrom};

  use super::*;

  type TestResult = Result<(), Box<dyn std::error::Error>>;

  /// A temporary root, the store under it, a source file beside the store and the source's bytes.
  type Fixture = (tempfile::TempDir, Store, PathBuf, Vec<u8>);

  /// A store and a 100-byte source file beside it.
  fn source() -> Result<Fixture, Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path().join("store"))?;
    let path = root.path().join("source.bin");
    let bytes: Vec<u8> = (0..100_u8).collect();
    fs::write(&path, &bytes)?;

    Ok((root, store, path, bytes))
  }

  #[test]
  fn a_front_to_back_read_hashes_every_byte_in_read_so_finish_reads_nothing_more() -> TestResult {
    let (_root, store, path, bytes) = source()?;
    let mut reader = store.open_source(&path)?;
    let mut seen = Vec::new();
    reader.read_to_end(&mut seen)?;

    assert_eq!(seen, bytes);
    // `finish` re-reads only `[hashed, len)`: nothing left here means the file came off the disk once.
    assert_eq!(reader.hashed, 100);
    assert_eq!(reader.finish()?, Key::from(blake3::hash(&bytes)));

    Ok(())
  }

  #[test]
  fn a_seek_ahead_leaves_a_gap_and_a_seek_back_rehashes_nothing() -> TestResult {
    let (_root, store, path, bytes) = source()?;
    let mut reader = store.open_source(&path)?;
    let mut ten = [0_u8; 10];
    reader.read_exact(&mut ten)?;

    assert_eq!(reader.hashed, 10);

    // Bytes past a gap are read for the caller but not hashed: hashing stays in order.
    reader.seek(SeekFrom::Start(50))?;
    reader.read_exact(&mut ten)?;

    assert_eq!(&ten, &bytes[50..60]);
    assert_eq!(reader.hashed, 10);

    // Back into the gap: a read that starts at the hashed edge extends it; a read wholly behind it adds nothing.
    reader.seek(SeekFrom::Start(10))?;
    reader.read_exact(&mut [0_u8; 30])?;

    assert_eq!(reader.hashed, 40);

    reader.seek(SeekFrom::Start(0))?;
    reader.read_exact(&mut ten)?;

    assert_eq!(reader.hashed, 40);

    // A read that straddles the edge hashes only its fresh tail.
    reader.seek(SeekFrom::Start(35))?;
    reader.read_exact(&mut ten)?;

    assert_eq!(reader.hashed, 45);
    assert_eq!(reader.finish()?, Key::from(blake3::hash(&bytes)));

    Ok(())
  }
}
