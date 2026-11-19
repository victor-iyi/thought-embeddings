//! Staging directories under `tmp/`: the guard that removes one unless it was installed, the rename that puts a
//! complete one in place, names no other process uses, and the one way a small file is replaced (written aside,
//! renamed into place).

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use super::Store;
use crate::durable::sync_dir;
use crate::error::{StoreError, io};
use crate::key::Key;
use crate::manifest::MANIFEST;

/// A staging directory that removes itself unless it was renamed into place.
pub(super) struct Staging(
  /// The directory under `tmp/`.
  PathBuf,
);

impl Drop for Staging {
  fn drop(&mut self) {
    if self.0.exists() {
      let _ = fs::remove_dir_all(&self.0);
    }
  }
}

impl std::ops::Deref for Staging {
  type Target = Path;
  fn deref(&self) -> &Path {
    &self.0
  }
}

impl Store {
  /// A new, empty staging directory for `key` under `tmp/`, removed when dropped unless installed.
  ///
  /// `key` is the artifact's key or a provisional one. The directory's name starts with it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the directory cannot be created.
  pub(super) fn staging_dir(&self, key: &Key) -> Result<Staging, StoreError> {
    let path = self.root.join("tmp").join(unique_name(key));
    fs::create_dir_all(&path).map_err(io(&path))?;

    Ok(Staging(path))
  }

  /// Renames a complete, synced staging directory into place as the artifact `key`.
  ///
  /// Returns `false` when another copy was already there: the staging copy is then discarded and the existing one
  /// kept. A directory without a manifest in the way is moved to quarantine and the rename tried once more.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the rename fails for another reason, or the parent directory cannot be created or synced.
  pub(super) fn install(&self, staging: &Path, key: &Key) -> Result<bool, StoreError> {
    let target = self.object_dir(key);

    if let Some(parent) = target.parent() {
      fs::create_dir_all(parent).map_err(io(parent))?;
    }

    for attempt in 0..2 {
      match fs::rename(staging, &target) {
        Ok(()) => {
          if let Some(parent) = target.parent() {
            sync_dir(parent)?;
          }

          return Ok(true);
        }
        Err(_) if target.join(MANIFEST).is_file() => {
          fs::remove_dir_all(staging).map_err(io(staging))?;
          return Ok(false);
        }
        // A directory with no manifest (an interrupted removal, say) would block this key for good: move it aside
        // and try once more.
        Err(_) if attempt == 0 && target.is_dir() => {
          let aside = self.root.join("quarantine").join(unique_name(key));
          fs::rename(&target, &aside).map_err(io(&target))?;
          tracing::warn!(%key, moved = %aside.display(), "moved an incomplete artifact directory aside");
        }
        Err(source) => return Err(StoreError::Io { path: target, source }),
      }
    }

    unreachable!("the second attempt returns")
  }
}

// Written under another name and renamed into place, so a reader meets the old file or the new one, never half of
// one, and a crash leaves one of the two.
/// Writes `bytes` to the new file `temp` and renames it to `path`, replacing what was there; `sync` flushes the bytes
/// to stable storage before the rename. `temp` is removed when either step fails.
///
/// `temp` is a name no other writer uses (one ending in [`unique_suffix`]), on the filesystem `path` is on.
///
/// # Errors
///
/// [`StoreError::Io`] naming `temp` if it cannot be written or synced, or `path` if the rename fails.
pub(crate) fn write_aside(temp: &Path, path: &Path, bytes: &[u8], sync: bool) -> Result<(), StoreError> {
  let written = fs::File::create(temp).and_then(|mut file| {
    file.write_all(bytes)?;

    if sync { file.sync_all() } else { Ok(()) }
  });

  // The error names the file its step touched: the temporary one for the write, the final one for the rename.
  let failed = match written {
    Ok(()) => fs::rename(temp, path).err().map(|source| (path, source)),
    Err(source) => Some((temp, source)),
  };

  let Some((at, source)) = failed else { return Ok(()) };
  let _ = fs::remove_file(temp);

  Err(StoreError::Io {
    path: at.to_owned(),
    source,
  })
}

// The temporary file sits beside `path`, so the rename never crosses a filesystem, and its name ends in a suffix no
// other writer shares: two writers of one path, in this process or another, never write into each other's file.
/// Replaces the file at `path` with `bytes` whole: a reader meets the old file or the new one, never half of one.
///
/// The bytes go to a new hidden file beside `path` (`.<name>.<unique suffix>.tmp`), which is renamed over `path`;
/// `sync` flushes them to stable storage before the rename. The temporary file is removed when either step fails.
/// For small files written often (a status, a request, a stamp), not for artifacts, which the store publishes.
///
/// # Errors
///
/// [`StoreError::InvalidPath`] if `path` names no file, and [`StoreError::Io`] naming the temporary file if it
/// cannot be written or synced, or `path` if the rename fails.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("status.json");
///
/// the_store::write_replacing(&path, br#"{"state":"running"}"#, false)?;
/// the_store::write_replacing(&path, br#"{"state":"done"}"#, true)?;
///
/// assert_eq!(std::fs::read(&path)?, br#"{"state":"done"}"#);
/// assert_eq!(std::fs::read_dir(dir.path())?.count(), 1, "no temporary file is left");
/// # Ok(())
/// # }
/// ```
pub fn write_replacing(path: &Path, bytes: &[u8], sync: bool) -> Result<(), StoreError> {
  let Some(name) = path.file_name() else {
    return Err(StoreError::InvalidPath(path.display().to_string()));
  };

  let temp = path.with_file_name(format!(".{}.{}.tmp", name.to_string_lossy(), unique_suffix()));

  write_aside(&temp, path, bytes, sync)
}

/// Counts names made in this process, so two made in the same nanosecond still differ.
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// `<pid>-<nanoseconds>-<count>`: a suffix no other name made by this or any other process shares.
pub(crate) fn unique_suffix() -> String {
  let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
  let count = COUNTER.fetch_add(1, Ordering::Relaxed);

  format!("{}-{nanos}-{count}", std::process::id())
}

/// A name no other staging directory, in this or any other process, will use.
///
/// It starts with the full key of the artifact the directory (or quarantined copy, or tier upload) belongs to, so a
/// sweep can take that key's lock before removing it.
pub(crate) fn unique_name(key: &Key) -> String {
  format!("{key}-{}", unique_suffix())
}

#[cfg(test)]
mod tests;
