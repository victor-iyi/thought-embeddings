//! The lock protocol under a collector that unlinks lock files: two lockers never hold one key's lock at once, and a
//! lock taken after an unlink is on the file at the path.

use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::*;
use crate::testing::TestResult;

/// How many times each locker takes the lock while the collector unlinks it.
const ROUNDS: usize = 2_000;

#[test]
fn two_lockers_never_hold_one_key_while_a_collector_unlinks_its_lock_file() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let key = Key::from(blake3::hash(b"raced"));

  let inside = AtomicUsize::new(0);
  let overlaps = AtomicUsize::new(0);
  let unlinked = AtomicUsize::new(0);
  let done = AtomicBool::new(false);
  let start = Barrier::new(3);

  let locker = || -> Result<(), StoreError> {
    start.wait();

    // A producer takes the lock inside `apart`, as here.
    crate::apart(|| -> Result<(), StoreError> {
      for _ in 0..ROUNDS {
        let lock = store.lock(&key)?;

        if inside.fetch_add(1, Ordering::SeqCst) != 0 {
          overlaps.fetch_add(1, Ordering::SeqCst);
        }

        std::thread::yield_now();
        inside.fetch_sub(1, Ordering::SeqCst);
        drop(lock);
      }

      Ok(())
    })
    .map_err(|source| StoreError::Io {
      path: store.lock_path(&key),
      source,
    })?
  };

  // What a collection does once it holds the key: unlink the lock file, then let go.
  let collector = || -> Result<(), StoreError> {
    start.wait();

    while !done.load(Ordering::SeqCst) {
      if let Some(lock) = store.try_lock_unfanned(&key)? {
        if inside.load(Ordering::SeqCst) != 0 {
          overlaps.fetch_add(1, Ordering::SeqCst);
        }

        store.unlink_lock(&key, lock)?;
        unlinked.fetch_add(1, Ordering::SeqCst);
      }

      std::thread::yield_now();
    }

    Ok(())
  };

  std::thread::scope(|scope| -> TestResult {
    let first = scope.spawn(locker);
    let second = scope.spawn(locker);
    let collecting = scope.spawn(collector);

    let lockers = [first.join(), second.join()];
    done.store(true, Ordering::SeqCst);

    for joined in lockers.into_iter().chain([collecting.join()]) {
      joined.map_err(|_| "a thread panicked")??;
    }

    Ok(())
  })?;

  assert!(
    unlinked.load(Ordering::SeqCst) > 0,
    "the collector unlinked the lock file"
  );

  assert_eq!(
    overlaps.load(Ordering::SeqCst),
    0,
    "two holders of one key's lock at once"
  );

  Ok(())
}

#[test]
fn a_lock_taken_after_its_file_was_unlinked_is_on_the_file_at_the_path() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let key = Key::from(blake3::hash(b"unlinked"));
  let path = store.lock_path(&key);

  let held = store.lock_unfanned(&key)?;
  store.unlink_lock(&key, held)?;
  assert_eq!(path.exists(), !cfg!(unix), "unlinked on Unix only");

  let _again = store.lock_unfanned(&key)?;
  assert!(path.is_file(), "the next locker made the file again");

  // Another opener of the path meets the lock just taken.
  let other = fs::File::open(&path)?;
  assert!(matches!(other.try_lock(), Err(fs::TryLockError::WouldBlock)));

  Ok(())
}
