//! The per-key lock: an operating-system file lock that lets one producer of a key run at a time on a machine.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use super::Store;
use crate::error::{StoreError, io};
use crate::key::Key;

/// Holds the operating system's lock (exclusive, or shared for a provisional key) on a per-key lock file.
///
/// The lock is released when this is dropped, and by the operating system if the process dies, so a crashed producer
/// never leaves a key locked. The lock file itself is never deleted: deleting it would let two processes lock two
/// different files of the same name.
pub(super) struct KeyLock {
  /// The open, locked lock file; closing it releases the lock.
  _file: fs::File,
}

impl Store {
  /// The lock file of `key`: `locks/<key>.lock`.
  fn lock_path(&self, key: &Key) -> PathBuf {
    self.root.join("locks").join(format!("{key}.lock"))
  }

  /// Opens (creating if needed, never truncating) the lock file of `key`, unlocked.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened.
  fn open_lock(&self, key: &Key) -> Result<(fs::File, PathBuf), StoreError> {
    let path = self.lock_path(key);

    let file = fs::OpenOptions::new()
      .write(true)
      .create(true)
      .truncate(false)
      .open(&path)
      .map_err(io(&path))?;

    Ok((file, path))
  }

  /// Tries the per-key lock once. `None` means another producer (in this or another process) holds it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locking fails for a reason other than contention.
  pub(super) fn try_lock(&self, key: &Key) -> Result<Option<KeyLock>, StoreError> {
    let (file, path) = self.open_lock(key)?;

    match file.try_lock() {
      Ok(()) => Ok(Some(KeyLock { _file: file })),
      Err(fs::TryLockError::WouldBlock) => Ok(None),
      Err(fs::TryLockError::Error(source)) => Err(StoreError::Io { path, source }),
    }
  }

  /// Takes the per-key lock shared, blocking only while someone holds it exclusively (a sweep removing that key's
  /// staging, for the moment it takes).
  ///
  /// Used for a provisional key, before its staging is created: any number of producers may share it, and an
  /// exclusive [`Store::try_lock`] (which `sweep_staging` and `gc` take before removing an entry) fails while one
  /// does.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locked.
  pub(super) fn lock_shared(&self, key: &Key) -> Result<KeyLock, StoreError> {
    let (file, path) = self.open_lock(key)?;
    file.lock_shared().map_err(io(&path))?;

    Ok(KeyLock { _file: file })
  }

  /// Takes the per-key lock, blocking (not polling) while another producer holds it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locked.
  pub(super) fn lock(&self, key: &Key) -> Result<KeyLock, StoreError> {
    let (file, path) = self.open_lock(key)?;

    match file.try_lock() {
      Ok(()) => return Ok(KeyLock { _file: file }),
      Err(fs::TryLockError::WouldBlock) => {}
      Err(fs::TryLockError::Error(source)) => return Err(StoreError::Io { path, source }),
    }

    tracing::info!(%key, "waiting for another producer of this key");

    let started = Instant::now();
    file.lock().map_err(io(&path))?;
    tracing::debug!(%key, waited_ms = started.elapsed().as_millis(), "took the key's lock");

    Ok(KeyLock { _file: file })
  }
}
