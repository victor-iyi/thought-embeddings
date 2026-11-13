//! Dropping the fingerprint records that can never answer again: those of source files that are gone.

use std::fs;
use std::path::Path;
use std::time::Duration;

use rayon::prelude::*;

use super::{Fingerprint, PARTIAL, SOURCES};
use crate::cancel::Cancel;
use crate::error::{StoreError, io};
use crate::store::Store;

impl Store {
  // A record is only ever looked up by its source's path, so one whose source is gone is dead weight for good. Each
  // entry costs a small read and a `stat` or two and shares nothing with the others, so they are judged in parallel.
  /// Counts the records in `sources/` whose source file no longer exists, and removes them when `remove` is set.
  ///
  /// Also counted: a record that does not parse, and a half-written record older than `partial_age` (its writer
  /// died before the rename). A source on a drive that is not mounted is missing, not gone: its record stays (see
  /// [`volume_present`]). `cancel` is checked before each record.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the cache cannot be listed or a record cannot be removed, and [`StoreError::Cancelled`]
  /// if `cancel` was set before every record was looked at (what was removed stays removed).
  pub(crate) fn prune_sources(
    &self,
    remove: bool,
    partial_age: Duration,
    cancel: &Cancel,
  ) -> Result<usize, StoreError> {
    let dir = self.root().join(SOURCES);

    let entries = fs::read_dir(&dir)
      .map_err(io(&dir))?
      .map(|entry| entry.map(|entry| entry.path()))
      .collect::<Result<Vec<_>, _>>()
      .map_err(io(&dir))?;

    let gone = entries
      .par_iter()
      .map(|path| {
        cancel.check()?;

        if !dead(path, partial_age) {
          return Ok(0);
        }

        if remove {
          match fs::remove_file(path) {
            // Another collection took it first.
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            removed => removed.map_err(io(path))?,
          }
        }

        Ok(1)
      })
      .sum::<Result<usize, StoreError>>()?;

    if remove && gone > 0 {
      tracing::info!(removed = gone, "dropped fingerprint records of sources that are gone");
    }

    Ok(gone)
  }
}

/// Whether the cache entry at `path` (one entry of `sources/`) can never answer a lookup again.
///
/// A half-written record counts once it is at least `partial_age` old.
fn dead(path: &Path, partial_age: Duration) -> bool {
  match path.extension().and_then(|extension| extension.to_str()) {
    Some("json") => match fs::read(path) {
      Ok(text) => serde_json::from_slice::<Fingerprint>(&text).map_or(true, |record| source_gone(&record)),
      // Unreadable just now is not the same as dead.
      Err(_) => false,
    },
    Some(PARTIAL) => fs::symlink_metadata(path)
      .and_then(|meta| meta.modified())
      .ok()
      .and_then(|written| written.elapsed().ok())
      .is_some_and(|age| age >= partial_age),
    // Not something this cache wrote.
    _ => false,
  }
}

/// Whether the source `record` describes no longer exists, on a volume that is there to look at.
fn source_gone(record: &Fingerprint) -> bool {
  let source = Path::new(&record.path);

  match fs::symlink_metadata(source) {
    Err(error)
      if matches!(
        error.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::NotADirectory
      ) =>
    {
      volume_present(source, record.identity.dev)
    }
    // It is there, or nothing can be known (no permission, an I/O error): nothing is dropped.
    _ => false,
  }
}

// A dataset on an external or network drive disappears whole when the drive is unmounted, and comes back unchanged.
// Dropping its records then would cost a full pass over every file for nothing. The nearest folder that still exists
// tells the two cases apart: on the record's own device, the drive is there and the file is really gone; on another
// device, the drive is away. Where devices have no numbers the answer is "away", so nothing is ever dropped.
/// Whether the volume a source was fingerprinted on is the one its nearest existing ancestor is on now.
///
/// `source` is the recorded path, which no longer exists; `dev` is the device number recorded with its fingerprint.
fn volume_present(source: &Path, dev: u64) -> bool {
  #[cfg(unix)]
  {
    use std::os::unix::fs::MetadataExt;

    source
      .ancestors()
      .skip(1)
      .find_map(|ancestor| fs::metadata(ancestor).ok())
      .is_some_and(|nearest| nearest.dev() == dev)
  }

  #[cfg(not(unix))]
  {
    let _ = (source, dev);

    false
  }
}
