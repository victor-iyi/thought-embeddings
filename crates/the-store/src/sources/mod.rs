//! Content fingerprints of source files outside the store, cached by a stamp so an unchanged file is hashed once.
//!
//! The cache lives in `<root>/sources/`: it is local to the machine (paths and inodes mean nothing elsewhere), never
//! published to a remote tier and never collected as an artifact.
//!
//! Four ways in. [`Store::fingerprint`] hashes a file, or returns the cached hash. [`Store::open_source`] hashes it
//! in the same pass a parser reads it. [`Store::remember_fingerprint`] records a hash computed while the file was
//! being written (a download). [`Store::source_state`] says what the cache knows, without reading the file. A
//! source's fingerprint is what a recipe takes as the input standing for that file.
//!
//! A cached fingerprint answers only for the exact file it was taken from: the same canonical path, size,
//! modification time, change time, inode and device. Anything else (a `chmod`, a rename, a restore from a backup, a
//! moved folder, another store) means the file must be read again. A caller that can only learn the fingerprint by
//! doing its whole job (a parser reading through [`Store::open_source`]) should ask [`Store::source_state`] first:
//! for a file that was only touched, one hashing pass with [`Store::fingerprint`] is far cheaper than the parse.

mod prune;
mod reader;

use std::fs::{self, Metadata};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

pub use reader::SourceReader;
use serde::{Deserialize, Serialize};

use crate::error::{StoreError, io, json};
use crate::hashing::hash_source;
use crate::key::Key;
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
  /// `meta` comes from [`fs::metadata`] or an open file, so symbolic links are already followed.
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

/// What the fingerprint cache knows about a source file, from its metadata alone: the answer of
/// [`Store::source_state`].
///
/// Every variant carries the file's size now, so a caller that wants it need not look the file up again.
///
/// # Examples
///
/// ```
/// use the_store::{Key, SourceState, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let source = root.path().join("subject.mat");
/// std::fs::write(&source, b"raw")?;
/// assert_eq!(store.source_state(&source)?, SourceState::Unseen { bytes: 3 });
///
/// let key = store.fingerprint(&source)?;
/// assert_eq!(store.source_state(&source)?, SourceState::Known { blake3: key, bytes: 3 });
///
/// // Rewritten: the cache remembers the path, but not this version of the file.
/// std::fs::write(&source, b"raw, edited")?;
/// let state = store.source_state(&source)?;
/// assert_eq!(state, SourceState::Stale { recorded: key, bytes: 11, modified: true });
/// assert_eq!((state.bytes(), state.fingerprint()), (11, None));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceState {
  /// The cache holds the fingerprint of exactly this file: nothing about it changed since it was hashed.
  Known {
    /// The BLAKE3 of the file's bytes.
    blake3: Key,
    /// The file's size.
    bytes: u64,
  },
  /// The cache holds a fingerprint for this path, taken from a file that no longer looks the same.
  Stale {
    /// The fingerprint the record holds, taken from the file as it was then. It says nothing certain about the
    /// file now. It lets a caller ask what the store would hold if the bytes turned out to be the same.
    recorded: Key,
    /// The file's size now.
    bytes: u64,
    /// Whether the size or the modification time differs from the record. `false` means only the change time, the
    /// inode or the device does (a `chmod`, a rename, a restore that kept the times): the bytes are most likely the
    /// ones already fingerprinted, and hashing the file again will most likely give the recorded key.
    modified: bool,
  },
  /// The cache holds nothing for this path.
  Unseen {
    /// The file's size.
    bytes: u64,
  },
}

impl SourceState {
  /// The file's size in bytes when the state was read.
  #[must_use]
  pub const fn bytes(&self) -> u64 {
    match *self {
      Self::Known { bytes, .. } | Self::Stale { bytes, .. } | Self::Unseen { bytes } => bytes,
    }
  }

  /// The file's fingerprint, when the cache holds it for the file as it is now.
  #[must_use]
  pub const fn fingerprint(&self) -> Option<Key> {
    match *self {
      Self::Known { blake3, .. } => Some(blake3),
      Self::Stale { .. } | Self::Unseen { .. } => None,
    }
  }
}

impl Store {
  /// The cache entry for the source `path`, by any name: relative, through a symbolic link, or canonical.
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

  /// Where the record of the source with this id is kept: `sources/<id>.json`.
  fn record_path(&self, id: &Key) -> PathBuf {
    self.root().join(SOURCES).join(format!("{id}.json"))
  }

  /// What the cache knows about `entry`, a file that now has `identity`.
  ///
  /// A cache file that cannot be read or parsed counts as no record.
  fn lookup(&self, entry: &Entry, identity: Identity) -> SourceState {
    let bytes = identity.bytes;

    let record = fs::read(self.record_path(&entry.id))
      .ok()
      .and_then(|text| serde_json::from_slice::<Fingerprint>(&text).ok())
      .filter(|record| record.path == entry.shown);

    match record {
      Some(record) if record.identity == identity => SourceState::Known {
        blake3: record.blake3,
        bytes,
      },
      Some(record) => SourceState::Stale {
        recorded: record.blake3,
        bytes,
        modified: record.identity.bytes != bytes || record.identity.mtime_ns != identity.mtime_ns,
      },
      None => SourceState::Unseen { bytes },
    }
  }

  /// Records `blake3` as the hash of `entry` at `identity` (as it was when hashed), replacing any earlier record
  /// atomically.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the cache directory or the record cannot be written, and [`StoreError::Json`] if the
  /// record cannot be serialised.
  fn remember(&self, entry: &Entry, identity: Identity, blake3: Key) -> Result<(), StoreError> {
    let cache_dir = self.root().join(SOURCES);
    let cache = self.record_path(&entry.id);

    let record = Fingerprint {
      path: entry.shown.clone(),
      identity,
      blake3,
    };

    // Written aside and renamed, so a concurrent reader sees the old entry or the new one, never half of one.
    let partial = cache_dir.join(format!("{}.{PARTIAL}", unique_name(&entry.id)));
    let text = serde_json::to_vec(&record).map_err(json(&partial))?;

    match fs::write(&partial, &text) {
      // `Store::open` made the directory; it is made again only if someone removed it since.
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
        fs::create_dir_all(&cache_dir).map_err(io(&cache_dir))?;
        fs::write(&partial, &text).map_err(io(&partial))?;
      }
      written => written.map_err(io(&partial))?,
    }

    fs::rename(&partial, &cache).map_err(io(&cache))?;

    Ok(())
  }

  // Cached by the file's canonical path, size, modification and change times, inode and device, so a file whose stamp
  // is unchanged is not read again. Read with buffered I/O, never mapped: another program owns the file.
  /// BLAKE3 of a source file's bytes, hashed once per version of the file.
  ///
  /// The first call reads and hashes the file, and records the hash in the store's local cache. Later calls answer
  /// from the cache without reading the file, for as long as the file's size, modification and change times, inode
  /// and device all stay the same. Any name for the file (a symbolic link, a relative path) shares one cache entry.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be read, and [`StoreError::SourceChanged`] if it changed while it was
  /// being hashed.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// let source = root.path().join("subject.mat");
  /// std::fs::write(&source, b"raw recording")?;
  ///
  /// let key = store.fingerprint(&source)?;
  /// assert_eq!(key, the_store::Key::from(blake3::hash(b"raw recording")));
  ///
  /// // A recipe takes the fingerprint as the input that stands for the file.
  /// let recipe = the_store::Recipe::new("demo.parsed", the_store::producer!("doc/fingerprint", 1)).input(key);
  /// assert_eq!(recipe.inputs, [key]);
  /// # Ok(())
  /// # }
  /// ```
  pub fn fingerprint(&self, path: impl AsRef<Path>) -> Result<Key, StoreError> {
    let entry = Self::entry(path.as_ref())?;
    let before = Identity::of(&fs::metadata(&entry.canonical).map_err(io(&entry.canonical))?);

    if let Some(blake3) = self.lookup(&entry, before).fingerprint() {
      return Ok(blake3);
    }

    let started = std::time::Instant::now();
    let (_, blake3) = hash_source(&entry.canonical, before.bytes)?;
    let after = Identity::of(&fs::metadata(&entry.canonical).map_err(io(&entry.canonical))?);

    if after != before {
      return Err(StoreError::SourceChanged(entry.canonical));
    }

    tracing::debug!(
      path = %entry.shown,
      bytes = before.bytes,
      ms = started.elapsed().as_millis(),
      "fingerprinted a source"
    );

    self.remember(&entry, before, blake3)?;

    Ok(blake3)
  }

  /// The fingerprint of a source if its stamp is unchanged since it was last hashed; never reads the file.
  ///
  /// [`Store::source_state`] gives the same answer and also says why there is none.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be found or its metadata read.
  pub fn cached_fingerprint(&self, path: impl AsRef<Path>) -> Result<Option<Key>, StoreError> {
    Ok(self.source_state(path)?.fingerprint())
  }

  /// What the cache knows about a source, and the file's size, from one look at its metadata; never reads the file.
  ///
  /// Ask this before work that can only learn the fingerprint by reading the whole file (a parse through
  /// [`Store::open_source`]). For a file that was only touched ([`SourceState::Stale`] with `modified` false), one
  /// hashing pass with [`Store::fingerprint`] will most likely find the result already in the store.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be found or its metadata read.
  ///
  /// # Examples
  ///
  /// See [`SourceState`].
  pub fn source_state(&self, path: impl AsRef<Path>) -> Result<SourceState, StoreError> {
    let entry = Self::entry(path.as_ref())?;
    let identity = Identity::of(&fs::metadata(&entry.canonical).map_err(io(&entry.canonical))?);

    Ok(self.lookup(&entry, identity))
  }

  /// Records a fingerprint computed while the file was written (a download), so it is never read to be hashed.
  ///
  /// `before` must be the file's metadata taken right after its last byte was written and hashed, and the file
  /// flushed. `blake3` is the hash of every byte written, in order.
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

/// The file extension of a record still being written, before it is renamed to `<id>.json`.
const PARTIAL: &str = "partial";

#[cfg(test)]
mod tests;
