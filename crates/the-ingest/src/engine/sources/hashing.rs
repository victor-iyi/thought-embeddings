//! The hash of a source the store holds no fingerprint for, through the store's own double-buffered reader, with the
//! unit's cancellation and progress.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use the_adapter::{IngestError, Job};
use the_store::{Key, Store, StoreError};

/// Bytes read and hashed between two looks at the cancellation flag: the store's step, of which a hash holds two.
#[cfg(test)]
pub(super) const HASH_PIECE: usize = Store::SOURCE_STEP;

/// The fingerprint and the size of the source at `path`, hashed a step at a time and recorded in the store's cache.
///
/// Each step is added to `done`, the bytes the unit's hashes read so far, which `job` is told.
///
/// # Errors
///
/// [`IngestError::Cancelled`] if `job` is cancelled, [`IngestError::Io`] if the file cannot be opened or read, and
/// [`IngestError::Store`] if its fingerprint cannot be recorded, or it changed while it was hashed.
///
/// # Examples
///
/// The test `a_hash_gives_the_files_digest_whatever_its_size_against_the_stores_own_reader` hashes files of every
/// size around a step boundary both through this function and through the store's own reader, and gets the same
/// digest; `a_hash_that_stands_in_for_a_parse_stops_at_a_cancellation_and_reports_its_progress` shows it cancelled.
pub(super) fn hash(store: &Store, path: &Path, job: &Job<'_>, done: &AtomicU64) -> Result<(Key, u64), IngestError> {
  let progress = |step: u64| job.progress(done.fetch_add(step, Ordering::Relaxed) + step);

  store
    .hash_and_remember(path, job.cancel(), progress)
    .map_err(|error| match error {
      StoreError::Cancelled => IngestError::Cancelled,
      StoreError::Io { path, source } => IngestError::Io { path, source },
      other => other.into(),
    })
}
