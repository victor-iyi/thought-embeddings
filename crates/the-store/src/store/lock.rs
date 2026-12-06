//! The per-key lock: an operating-system file lock that lets one producer of a key run at a time on a machine; and
//! the store-wide lock that keeps pins and an applied garbage collection apart.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::Store;
use crate::error::{StoreError, io};
use crate::key::Key;

/// The lock file pins (shared) and an applied garbage collection (exclusive) take: `locks/gc.lock`.
const GC_LOCK: &str = "gc.lock";

// Each round lost means a collection unlinked the file between this locker's open and its lock, which takes a
// collection of the key's artifact every time; the bound only turns a store gone wrong into an error.
/// How many times a lock is taken again after its file was unlinked under it.
const RELOCKS: usize = 64;

/// Holds the operating system's lock (exclusive, or shared for a provisional key) on a lock file.
///
/// The lock is released when this is dropped, and by the operating system if the process dies, so a crashed producer
/// never leaves a key locked. A key's lock file is unlinked only by its holder ([`Store::unlink_lock`]), and a
/// locker that then finds the file it locked no longer at its path takes the lock again on the file there now, so two
/// lockers never each hold "the" lock of one key through two files.
pub(super) struct KeyLock {
  /// The open, locked lock file; closing it releases the lock.
  _file: fs::File,
}

/// How a lock is taken.
#[derive(Clone, Copy)]
enum Mode {
  /// Exclusive, once: `None` when someone else holds it.
  Try,
  /// Exclusive, blocking while someone else holds it.
  Wait,
  /// Shared, blocking while someone holds it exclusively.
  Shared,
}

impl Store {
  /// The lock file of `key`: `locks/<key>.lock`.
  fn lock_path(&self, key: &Key) -> PathBuf {
    self.root.join("locks").join(format!("{key}.lock"))
  }

  /// Opens (creating if needed, never truncating) the lock file at `path`, unlocked.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened.
  fn open_lock(path: &Path) -> Result<fs::File, StoreError> {
    fs::OpenOptions::new()
      .write(true)
      .create(true)
      .truncate(false)
      .open(path)
      .map_err(io(path))
  }

  /// Takes the lock on the file at `path` as `mode` says, and keeps it only once that file is still the one at
  /// `path`; `None` when `mode` is [`Mode::Try`] and someone else holds it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened, locked or looked up, or kept being unlinked under the locker.
  fn acquire(path: &Path, mode: Mode, key: Option<&Key>) -> Result<Option<KeyLock>, StoreError> {
    let mut waited = false;

    for _ in 0..RELOCKS {
      let file = Self::open_lock(path)?;

      match mode {
        Mode::Shared => file.lock_shared().map_err(io(path))?,
        Mode::Try | Mode::Wait => match file.try_lock() {
          Ok(()) => {}
          Err(fs::TryLockError::WouldBlock) if matches!(mode, Mode::Try) => return Ok(None),
          Err(fs::TryLockError::WouldBlock) => {
            if !waited && let Some(key) = key {
              tracing::info!(%key, "waiting for another producer of this key");
            }

            waited = true;

            let started = Instant::now();
            file.lock().map_err(io(path))?;
            tracing::debug!(path = %path.display(), waited_ms = started.elapsed().as_millis(), "took the lock");
          }
          Err(fs::TryLockError::Error(source)) => {
            return Err(StoreError::Io {
              path: path.to_owned(),
              source,
            });
          }
        },
      }

      if still_linked(&file, path)? {
        return Ok(Some(KeyLock { _file: file }));
      }

      // The holder before this one unlinked the file: dropping it releases the stale lock, and the next round opens
      // the file at the path now.
    }

    Err(StoreError::Io {
      path: path.to_owned(),
      source: std::io::Error::other("the lock file was unlinked under every attempt to lock it"),
    })
  }

  // No section that tries a key's lock fans out work today, so there is no `try_lock` taken inside `apart`; the name
  // says at each call that the section needs no lent pool.
  /// Tries the per-key lock once, for a section that fans out no parallel work while it holds the lock (renames and
  /// removals only), so it needs no lent pool.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locking fails for a reason other than contention.
  ///
  /// # Panics
  ///
  /// In debug builds, on a leaf-lane thread.
  pub(super) fn try_lock_unfanned(&self, key: &Key) -> Result<Option<KeyLock>, StoreError> {
    crate::io::assert_off_leaf("a key lock");
    Self::acquire(&self.lock_path(key), Mode::Try, Some(key))
  }

  /// Takes the per-key lock shared, blocking only while someone holds it exclusively (a sweep removing that key's
  /// staging, for the moment it takes).
  ///
  /// Used for a provisional key, before its staging is created: any number of producers may share it, and an
  /// exclusive [`Store::try_lock_unfanned`] (which `sweep_staging` and `gc` take before removing an entry) fails
  /// while one does.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locked.
  ///
  /// # Panics
  ///
  /// In debug builds, on a leaf-lane thread or outside [`crate::apart`].
  pub(super) fn lock_shared(&self, key: &Key) -> Result<KeyLock, StoreError> {
    crate::io::assert_off_leaf("a key lock");
    assert_apart();
    let path = self.lock_path(key);

    Self::acquire(&path, Mode::Shared, Some(key))?.ok_or_else(|| never_refused(&path))
  }

  /// Takes the per-key lock from inside [`crate::apart`], blocking (not polling) while another producer holds it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locked.
  ///
  /// # Panics
  ///
  /// In debug builds, on a leaf-lane thread or outside [`crate::apart`].
  pub(super) fn lock(&self, key: &Key) -> Result<KeyLock, StoreError> {
    crate::io::assert_off_leaf("a key lock");
    assert_apart();
    self.lock_unfanned(key)
  }

  /// Takes the per-key lock, blocking while another producer holds it, for a section that fans out no parallel work
  /// while it holds the lock (renames and removals only), so it needs no lent pool.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locked.
  ///
  /// # Panics
  ///
  /// In debug builds, on a leaf-lane thread.
  pub(super) fn lock_unfanned(&self, key: &Key) -> Result<KeyLock, StoreError> {
    crate::io::assert_off_leaf("a key lock");
    let path = self.lock_path(key);

    Self::acquire(&path, Mode::Wait, Some(key))?.ok_or_else(|| never_refused(&path))
  }

  // The file is unlinked while it is still locked, so a locker blocked on it wakes to a file no longer at the path,
  // finds that out and locks the one there now. Elsewhere than Unix that cannot be found out, so the file stays.
  /// Removes `key`'s lock file, then releases `lock`, which must be that key's exclusive lock.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file is there and cannot be removed.
  pub(super) fn unlink_lock(&self, key: &Key, lock: KeyLock) -> Result<(), StoreError> {
    if cfg!(unix) {
      let path = self.lock_path(key);

      match fs::remove_file(&path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(source) => return Err(StoreError::Io { path, source }),
      }
    }

    drop(lock);

    Ok(())
  }

  /// The store-wide lock of pins and garbage collection: exclusive for a collection that removes, shared for a pin
  /// being written; blocks while the other kind holds it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locked.
  pub(super) fn gc_lock(&self, exclusive: bool) -> Result<KeyLock, StoreError> {
    let path = self.root.join("locks").join(GC_LOCK);
    let mode = if exclusive { Mode::Wait } else { Mode::Shared };

    Self::acquire(&path, mode, None)?.ok_or_else(|| never_refused(&path))
  }
}

// A section under a key lock that fans work out on the caller's pool can wait for ever on a job that needs this very
// lock: inside `apart` its jobs stay on a lent pool no other producer reaches.
/// Panics in debug builds when a key lock is taken outside [`crate::apart`].
fn assert_apart() {
  debug_assert!(
    crate::is_apart(),
    "a key lock outside `apart`: run the locked section in `Store::apart`, or take the lock unfanned if it fans out \
     nothing"
  );
}

/// The error for a blocking lock that answered "held by someone else", which only a single try can.
fn never_refused(path: &Path) -> StoreError {
  StoreError::Io {
    path: path.to_owned(),
    source: std::io::Error::other("a blocking lock returned without the lock"),
  }
}

/// Whether `file`, open and locked, is still the file at `path`: same device and inode, on Unix.
///
/// # Errors
///
/// [`StoreError::Io`] if either cannot be looked up for a reason other than the path being gone.
#[cfg(unix)]
fn still_linked(file: &fs::File, path: &Path) -> Result<bool, StoreError> {
  use std::os::unix::fs::MetadataExt as _;

  let held = file.metadata().map_err(io(path))?;

  match fs::metadata(path) {
    Ok(now) => Ok((now.dev(), now.ino()) == (held.dev(), held.ino())),
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
    Err(source) => Err(StoreError::Io {
      path: path.to_owned(),
      source,
    }),
  }
}

/// Elsewhere than Unix a lock file is never unlinked, so the file locked is always the one at the path.
///
/// # Errors
///
/// None.
#[cfg(not(unix))]
fn still_linked(_file: &fs::File, _path: &Path) -> Result<bool, StoreError> {
  Ok(true)
}

#[cfg(test)]
mod tests;

#[cfg(all(test, debug_assertions))]
mod leaf_tests {
  //! A leaf-lane thread never takes a key lock.

  use std::panic::{AssertUnwindSafe, catch_unwind};

  use super::*;
  use crate::io::{Lane, build_lane};
  use crate::testing::TestResult;

  #[test]
  fn a_leaf_thread_that_takes_a_key_lock_is_caught() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let key = Key::from(blake3::hash(b"leaf"));
    let leaf = build_lane(Lane::Leaf, 1)?;

    let caught = leaf.install(|| {
      [
        catch_unwind(AssertUnwindSafe(|| drop(store.lock_shared(&key)))).is_err(),
        catch_unwind(AssertUnwindSafe(|| drop(store.lock(&key)))).is_err(),
        catch_unwind(AssertUnwindSafe(|| drop(store.try_lock_unfanned(&key)))).is_err(),
        catch_unwind(AssertUnwindSafe(|| drop(store.lock_unfanned(&key)))).is_err(),
      ]
    });

    assert_eq!(
      caught, [true; 4],
      "every way to take a key lock panics on a leaf thread"
    );

    Ok(())
  }

  #[test]
  fn a_key_lock_outside_apart_is_caught() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let key = Key::from(blake3::hash(b"apart"));

    let caught = [
      catch_unwind(AssertUnwindSafe(|| drop(store.lock_shared(&key)))).is_err(),
      catch_unwind(AssertUnwindSafe(|| drop(store.lock(&key)))).is_err(),
    ];

    assert_eq!(caught, [true; 2], "lock_shared and lock each panic outside `apart`");

    let inside = crate::apart(|| -> Result<(), StoreError> {
      drop(store.lock_shared(&key)?);
      drop(store.lock(&key)?);

      Ok(())
    })?;

    assert!(inside.is_ok(), "inside `apart` each takes the lock: {inside:?}");
    assert!(
      store.lock_unfanned(&key).is_ok(),
      "the unfanned lock is taken anywhere else"
    );
    assert!(store.try_lock_unfanned(&key)?.is_some(), "and so is the unfanned try");

    Ok(())
  }
}
