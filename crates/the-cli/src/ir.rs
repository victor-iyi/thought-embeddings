//! A recording's JSON description, read on its own.
//!
//! A build's summary prints each recording's provenance. Opening the recording for that would map every table and
//! check every row again. The description is a plain JSON file of an artifact the store has already verified, so it
//! is read alone here: one small file. A pinned dataset's index is read the same way by
//! [`pinned_index`](the::ingest::pinned_index).

use the::ingest::IngestError;
use the::ir::{RecordingEntry, RecordingMeta};
use the::store::Store;

/// The description of the recording `entry` names: its identity, streams, counts and provenance.
///
/// # Errors
///
/// [`IngestError::MissingArtifact`] if the store no longer holds the recording, [`IngestError::Store`] if the store
/// fails, and [`IngestError::Ir`] if the description cannot be read or was written by another IR version.
pub(crate) fn recording_meta(store: &Store, entry: &RecordingEntry) -> Result<RecordingMeta, IngestError> {
  let artifact = store.get(&entry.key)?.ok_or(IngestError::MissingArtifact(entry.key))?;

  Ok(RecordingMeta::read(&artifact.dir)?)
}

#[cfg(test)]
mod tests;
