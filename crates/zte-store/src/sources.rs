//! Content fingerprints of source files outside the store, cached by a stamp so an unchanged file is hashed once.
//!
//! The cache lives in `<root>/sources/`: it is local to the machine (paths and inodes mean nothing elsewhere), never
//! published to a remote tier and never collected as an artifact.

use std::fs::{self, Metadata};
use std::path::Path;
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};

use crate::error::{StoreError, io, json};
use crate::key::Key;
use crate::manifest::hash_source;
use crate::store::{Store, unique_name};

/// Name of the source-fingerprint cache directory under the store root.
pub(crate) const SOURCES: &str = "sources";

/// What identifies one version of a file on this machine, short of reading it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Identity {
  pub(crate) bytes: u64,
  pub(crate) mtime_ns: u128,
  /// Change time: user code cannot set it, so a rewrite that restores the modification time still shows.
  pub(crate) ctime_ns: i128,
  pub(crate) inode: u64,
  pub(crate) dev: u64,
}

impl Identity {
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

/// One cached fingerprint.
#[derive(Debug, Serialize, Deserialize)]
struct Fingerprint {
  path: String,
  identity: Identity,
  blake3: Key,
}

impl Store {
  // Cached by the file's canonical path, size, modification and change times, inode and device, so a file whose stamp
  // is unchanged is not read again. Read with buffered I/O, never mapped: another program owns the file.
  /// BLAKE3 of a source file's bytes, hashed once per version; [`StoreError::SourceChanged`] if it changes mid-hash.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be read, and [`StoreError::SourceChanged`] if it changed while it was
  /// being hashed.
  pub fn fingerprint(&self, path: impl AsRef<Path>) -> Result<Key, StoreError> {
    let path = path.as_ref();
    let canonical = fs::canonicalize(path).map_err(io(path))?;
    let id = Key::from(blake3::hash(canonical.as_os_str().as_encoded_bytes()));
    let cache_dir = self.root().join(SOURCES);
    let cache = cache_dir.join(format!("{id}.json"));
    let shown = canonical.to_string_lossy().into_owned();

    let before = Identity::of(&fs::metadata(&canonical).map_err(io(&canonical))?);
    if let Ok(text) = fs::read(&cache)
      && let Ok(cached) = serde_json::from_slice::<Fingerprint>(&text)
      && cached.identity == before
      && cached.path == shown
    {
      return Ok(cached.blake3);
    }

    let started = std::time::Instant::now();
    let (_, blake3) = hash_source(&canonical)?;
    let after = Identity::of(&fs::metadata(&canonical).map_err(io(&canonical))?);
    if after != before {
      return Err(StoreError::SourceChanged(canonical));
    }
    tracing::debug!(path = %shown, bytes = before.bytes, ms = started.elapsed().as_millis(), "fingerprinted a source");

    let entry = Fingerprint {
      path: shown,
      identity: before,
      blake3,
    };
    fs::create_dir_all(&cache_dir).map_err(io(&cache_dir))?;
    // Written aside and renamed, so a concurrent reader sees the old entry or the new one, never half of one.
    let partial = cache_dir.join(format!("{}.partial", unique_name(&id)));
    let text = serde_json::to_vec(&entry).map_err(json(&partial))?;
    fs::write(&partial, text).map_err(io(&partial))?;
    fs::rename(&partial, &cache).map_err(io(&cache))?;
    Ok(blake3)
  }
}
