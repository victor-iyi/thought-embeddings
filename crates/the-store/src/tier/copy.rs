//! Copies between a directory tier and a local directory: the parent directories first, then every file on the leaf
//! lane, each its own task, and (for a whole copy) the manifest last, once every file is in.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::ThreadPool;
use rayon::prelude::*;

use super::DirTier;
use super::mount::{MKDIR, READ, WRITE};
use crate::cancel::Cancel;
use crate::error::{StoreError, io};
use crate::hashing::copy_hashed;
use crate::io::Permits;
use crate::key::Key;
use crate::manifest::{MANIFEST, Manifest, safe_path};

/// Which way a copy goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Way {
  /// From the tier to a local directory.
  Down,
  /// From a local directory to the tier.
  Up,
}

impl Way {
  /// The kind of mount call one file's copy is.
  const fn kind(self) -> &'static str {
    match self {
      Self::Down => READ,
      Self::Up => WRITE,
    }
  }
}

/// The paths `manifest` lists, each checked with [`safe_path`] before anything is copied.
///
/// # Errors
///
/// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] for a path that may not name an artifact file.
fn relatives(manifest: &Manifest) -> Result<Vec<&Path>, StoreError> {
  manifest.files.iter().map(|file| safe_path(&file.path)).collect()
}

// Every caller that holds a key's lock (a fetch, a commit's upload) runs inside `apart`, and a push holds no lock, so
// waiting here for the leaf lane never holds up a thread another job needs. A leaf task takes no lock and waits on
// nothing but a hash permit.
/// Runs `task` for every index below `count` on `pool`, each index a task of its own; the rows in index order, or
/// the error of the lowest index that failed.
///
/// # Errors
///
/// The error `task` gave at the lowest failing index.
fn fan_out(
  pool: &ThreadPool,
  count: usize,
  task: impl Fn(usize) -> Result<bool, StoreError> + Sync,
) -> Result<Vec<bool>, StoreError> {
  let rows: Vec<Result<bool, StoreError>> =
    pool.install(|| (0..count).into_par_iter().with_max_len(1).map(&task).collect());

  rows.into_iter().collect()
}

impl DirTier {
  /// Makes the parent directories `relatives` need under `to`, each distinct one once, in sorted order; `to`
  /// itself exists already. Only directories on the tier are counted as mount calls.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if a directory cannot be made.
  fn make_parents(&self, to: &Path, relatives: &[&Path], way: Way) -> Result<(), StoreError> {
    let parents: BTreeSet<&Path> = relatives
      .iter()
      .filter_map(|relative| relative.parent())
      .filter(|parent| !parent.as_os_str().is_empty())
      .collect();

    for parent in parents {
      let path = to.join(parent);

      match way {
        Way::Up => self.mount(MKDIR, || fs::create_dir_all(&path)),
        Way::Down => fs::create_dir_all(&path),
      }
      .map_err(io(&path))?;
    }

    Ok(())
  }

  /// Copies every file `manifest` lists from `from` to `to`, the existing directory, then the manifest itself;
  /// `way` says which of the two is on the tier.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] for a path that may not name an artifact file (then
  /// nothing is copied), and [`StoreError::Io`] if a directory cannot be made or a file copied: the lowest such file
  /// in the manifest's order is named.
  pub(super) fn copy_tree(&self, manifest: &Manifest, from: &Path, to: &Path, way: Way) -> Result<(), StoreError> {
    let relatives = relatives(manifest)?;
    self.make_parents(to, &relatives, way)?;

    fan_out(crate::io::pool(crate::io::Lane::Leaf), relatives.len(), |index| {
      let (source, target) = (from.join(relatives[index]), to.join(relatives[index]));

      self
        .mount(way.kind(), || fs::copy(&source, &target))
        .map(|_| true)
        .map_err(io(&source))
    })?;

    // The manifest goes last, after every file is in: its presence is what marks a copy complete.
    let source = from.join(MANIFEST);

    self
      .mount(way.kind(), || fs::copy(&source, to.join(MANIFEST)))
      .map_err(io(&source))?;

    Ok(())
  }

  /// [`Tier::fetch_hashed`](super::Tier::fetch_hashed) on `pool`, each buffer hashed under a permit of `permits`.
  ///
  /// Each file's copy is one read on the mount. A file that is missing or differs from its entry stops the copies
  /// not yet done, and a cancel stops them before their next buffer.
  ///
  /// # Errors
  ///
  /// As [`Tier::fetch_hashed`](super::Tier::fetch_hashed), naming the lowest failing file in the manifest's order.
  pub(super) fn fetch_hashed_on(
    &self,
    key: &Key,
    manifest: &Manifest,
    dest: &Path,
    cancel: &Cancel,
    pool: &ThreadPool,
    permits: &Permits,
  ) -> Result<bool, StoreError> {
    cancel.check()?;

    let dir = self.object_dir(key);
    let relatives = relatives(manifest)?;
    self.make_parents(dest, &relatives, Way::Down)?;

    let stop = AtomicBool::new(false);

    let copied = fan_out(pool, relatives.len(), |index| {
      // Looked at before the call, so a copy that never starts is not counted as a read.
      if cancel.is_cancelled() || stop.load(Ordering::Relaxed) {
        return Ok(false);
      }

      let (source, target) = (dir.join(relatives[index]), dest.join(relatives[index]));
      let entry = &manifest.files[index];

      self.mount(READ, || {
        copy_hashed(&source, &target, entry, key, permits, cancel, &stop).map_err(|error| match error {
          // A file the manifest names and the tier lacks is a torn copy, as a file that differs is.
          StoreError::Io { path, source: missing }
            if path == source && missing.kind() == std::io::ErrorKind::NotFound =>
          {
            StoreError::Corrupt {
              key: *key,
              path: entry.path.clone(),
            }
          }
          other => other,
        })
      })
    });

    // A cancel wins over whatever the copies it stopped reported.
    cancel.check()?;
    copied?;

    Ok(true)
  }
}
