//! Sweeps of `tmp/` and `quarantine/`: finding, and removing, the entries interrupted producers and failed reads left
//! behind, without ever touching the staging of a producer that is still running.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use rayon::prelude::*;

use super::{GcOptions, Store};
use crate::cancel::Cancel;
use crate::error::{StoreError, io};
use crate::key::Key;

/// The entries of `tmp/` or `quarantine/` named after one key, or one entry named after none.
struct Group {
  /// The key the entries' names start with, if they start with one.
  key: Option<Key>,
  /// The entries: directories or stray files.
  paths: Vec<PathBuf>,
}

/// What a sweep of `tmp/` or `quarantine/` found.
#[derive(Clone, Copy, Default)]
pub(super) struct Swept {
  /// Entries old enough to go whose key no producer holds.
  pub(super) stale: usize,
  /// The stale entries this sweep removed.
  pub(super) removed: usize,
  /// Whether a cancellation stopped it before every entry was looked at.
  cancelled: bool,
}

impl Store {
  // Entries named after one key are handled together, under one hold of that key's lock: two of them handled at the
  // same time would each try the lock, and the one that lost would be spared as if a producer held it. Different keys
  // share nothing, so the groups run in parallel; the tallies are folded in listing order.
  /// Looks at every entry of `sub` that `stale` selects and whose key no producer holds, and removes each when
  /// `remove` is set.
  ///
  /// An entry whose name starts with a key is only touched while that key's lock is held.
  ///
  /// # Arguments
  ///
  /// * `sub` - the store subdirectory to sweep: `tmp` or `quarantine`.
  /// * `stale` - whether an entry is old enough to go, given its path and whether it is named after a key.
  /// * `cancel` - checked before each group of entries.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the directory cannot be listed, a lock file opened or an entry removed (other entries may
  /// be gone by then), and [`StoreError::Cancelled`] if `cancel` was set before every entry was looked at.
  pub(super) fn sweep_entries(
    &self,
    sub: &str,
    stale: impl Fn(&Path, bool) -> bool + Sync,
    remove: bool,
    cancel: &Cancel,
  ) -> Result<Swept, StoreError> {
    let dir = self.root.join(sub);
    let mut groups: Vec<Group> = Vec::new();
    let mut by_key: HashMap<Key, usize> = HashMap::new();

    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
      let entry = entry.map_err(io(&dir))?;
      let key = entry_key(&entry.file_name().to_string_lossy());

      // An entry joins the group of its key; the first of a key, and every entry named after none, starts a group.
      if let Some(at) = key.and_then(|key| by_key.get(&key).copied()) {
        groups[at].paths.push(entry.path());
        continue;
      }

      if let Some(key) = key {
        by_key.insert(key, groups.len());
      }

      groups.push(Group {
        key,
        paths: vec![entry.path()],
      });
    }

    let swept: Vec<Result<Swept, StoreError>> = groups
      .par_iter()
      .map(|group| self.sweep_group(group, &stale, remove, cancel))
      .collect();

    let mut total = Swept::default();

    for group in swept {
      let group = group?;
      total.stale += group.stale;
      total.removed += group.removed;
      total.cancelled |= group.cancelled;
    }

    if total.cancelled {
      return Err(StoreError::Cancelled);
    }

    Ok(total)
  }

  /// Sweeps the entries of one group: nothing if `cancel` is set or a producer holds the group's key.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the key's lock file cannot be opened or an entry cannot be removed.
  fn sweep_group(
    &self,
    group: &Group,
    stale: &(impl Fn(&Path, bool) -> bool + Sync),
    remove: bool,
    cancel: &Cancel,
  ) -> Result<Swept, StoreError> {
    let mut swept = Swept::default();

    if cancel.is_cancelled() {
      swept.cancelled = true;
      return Ok(swept);
    }

    let old: Vec<&PathBuf> = group
      .paths
      .iter()
      .filter(|path| stale(path, group.key.is_some()))
      .collect();

    if old.is_empty() {
      return Ok(swept);
    }

    // Taken once and held until the entries are gone: a live producer holds this lock (exclusive, or shared for a
    // provisional key) for as long as its staging exists, so an entry is never removed under one.
    let _lock = match &group.key {
      // Removals only, nothing fanned out under the lock: the section needs no lent pool.
      Some(key) => match self.try_lock_unfanned(key)? {
        Some(lock) => Some(lock),
        None => return Ok(swept),
      },
      None => None,
    };

    // One after another: one key's entries share the lock held above; it is the keys that are swept in parallel.
    for path in old {
      swept.stale += 1;

      if remove && remove_entry(path)? {
        swept.removed += 1;
      }
    }

    Ok(swept)
  }

  // Safe while producers run: a live producer holds its key's lock (exclusive, or shared for a provisional key in
  // `create_keyed_after`) for as long as its staging exists, and each entry is removed while holding that lock
  // exclusively. An entry not named after a key (a stray file, an older build's staging, some other tool's scratch, a
  // pin or a stamp being written) is left until it is as old as garbage collection's staging threshold.
  /// Removes every staging entry under `tmp/` whose key no producer holds, at once, and returns how many went.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the staging area cannot be listed or an entry cannot be removed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Key, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  ///
  /// // What a killed producer leaves: a staging directory named after its key.
  /// let key = Key::from(blake3::hash(b"interrupted"));
  /// std::fs::create_dir(root.path().join("tmp").join(format!("{key}-1-2-3")))?;
  ///
  /// assert_eq!(store.sweep_staging()?, 1);
  /// assert_eq!(store.sweep_staging()?, 0, "nothing is left to sweep");
  /// # Ok(())
  /// # }
  /// ```
  pub fn sweep_staging(&self) -> Result<usize, StoreError> {
    let unnamed_age = GcOptions::default().staging_older_than;
    let stale = |path: &Path, named: bool| named || is_older(path, unnamed_age);
    let removed = self.sweep_entries("tmp", stale, true, &Cancel::new())?.removed;

    if removed > 0 {
      tracing::info!(removed, "swept staging left by interrupted producers");
    }

    Ok(removed)
  }
}

/// Removes one staging or quarantine entry, a directory or a stray file; `false` if it was already gone.
///
/// # Errors
///
/// [`StoreError::Io`] if the entry cannot be read or removed for a reason other than being gone.
fn remove_entry(path: &Path) -> Result<bool, StoreError> {
  let removed = fs::symlink_metadata(path).and_then(|entry| {
    if entry.is_dir() {
      fs::remove_dir_all(path)
    } else {
      fs::remove_file(path)
    }
  });

  match removed {
    Ok(()) => Ok(true),
    // Its producer finished, or another sweep took it, between the listing and now.
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
    Err(source) => Err(StoreError::Io {
      path: path.to_owned(),
      source,
    }),
  }
}

/// The key a staging or quarantine entry is named after: the first 64 characters of its name, when they are one.
///
/// `name` is the entry's file name: one made by [`unique_name`](super::unique_name), or anything else found there.
pub(super) fn entry_key(name: &str) -> Option<Key> {
  name.get(..64).and_then(|hex| hex.parse().ok())
}

/// Whether `path` was last modified at least `age` ago; `false` when that cannot be read or lies in the future.
///
/// A symbolic link is judged by itself, not by its target.
pub(super) fn is_older(path: &Path, age: Duration) -> bool {
  fs::symlink_metadata(path)
    .and_then(|meta| meta.modified())
    .ok()
    .and_then(|time| time.elapsed().ok())
    .is_some_and(|elapsed| elapsed >= age)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn a_cancel_stops_a_sweep_before_each_group_of_entries() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;

    let staging = root
      .path()
      .join("tmp")
      .join(format!("{}-1-2-3", Key::from(blake3::hash(b"left"))));

    fs::create_dir(&staging)?;

    let cancel = Cancel::new();
    cancel.cancel();

    assert!(matches!(
      store.sweep_entries("tmp", |_, _| true, true, &cancel),
      Err(StoreError::Cancelled)
    ));

    assert!(staging.is_dir(), "a cancelled sweep removes nothing");

    let swept = store.sweep_entries("tmp", |_, _| true, true, &Cancel::new())?;

    assert_eq!((swept.stale, swept.removed), (1, 1));
    assert!(!staging.exists());

    Ok(())
  }

  #[test]
  fn removing_an_entry_that_is_already_gone_is_not_an_error() -> TestResult {
    let dir = tempfile::tempdir()?;
    let (folder, file) = (dir.path().join("staging"), dir.path().join("stray.partial"));
    fs::create_dir_all(folder.join("nested"))?;
    fs::write(&file, b"x")?;

    assert!(remove_entry(&folder)?, "a directory goes with what it holds");
    assert!(remove_entry(&file)?);
    assert!(!remove_entry(&folder)?, "gone already: nothing removed, no error");
    assert!(!remove_entry(&file)?);

    Ok(())
  }

  #[test]
  fn an_entry_is_named_after_a_key_only_when_its_first_64_characters_are_one() {
    let key = Key::from(blake3::hash(b"entry"));

    assert_eq!(entry_key(&format!("{key}-1-2-3")), Some(key));
    assert_eq!(entry_key(&key.to_hex()), Some(key));
    assert_eq!(entry_key("pin-latest-1-2-3"), None);

    assert_eq!(
      entry_key(&format!("stamp-{key}-1-2-3")),
      None,
      "a stamp being written is not staging"
    );

    assert_eq!(entry_key(&key.to_hex()[..63]), None);
  }
}
