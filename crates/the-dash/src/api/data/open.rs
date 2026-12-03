//! Finding what a path names: the datasets the store pins, one by its id, and one of its recordings by name or key.

use the_ir::{DATASET_PIN, Dataset, DatasetId, DatasetIndex, Recording, RecordingEntry, RecordingId};
use the_store::{Key, Store};

use super::missing;
use crate::api::route;
use crate::error::DashError;

/// A recording opened from its dataset, with the entry the dataset's index holds for it.
///
/// # Examples
///
/// Crate-private: what [`open`] returns for `data/{dataset}/{recording}`.
pub(super) struct Opened {
  /// The dataset's index key.
  pub(super) key: Key,
  /// The dataset.
  pub(super) dataset: Dataset,
  /// The recording's entry in the index.
  pub(super) entry: RecordingEntry,
  /// The recording, its samples mapped.
  pub(super) recording: Recording,
}

/// A recording's name in a path: its subject, session, task and run, those it has, joined by dots.
///
/// # Examples
///
/// Crate-private: subject `A` doing task `reading` is `A.reading`; with session `2`, `A.2.reading`.
pub(super) fn name(id: &RecordingId) -> String {
  let parts = [
    Some(id.subject.as_str()),
    id.session.as_deref(),
    Some(id.task.as_str()),
    id.run.as_deref(),
  ];

  parts.into_iter().flatten().collect::<Vec<_>>().join(".")
}

/// Every dataset `store` pins, with its index key and index, by id.
///
/// # Errors
///
/// The store's errors, and the IR's for an index that does not read.
pub(super) fn indices(store: &Store) -> Result<Vec<(Key, DatasetIndex)>, DashError> {
  let mut found = Vec::new();

  for (_, key) in store.pins_with_prefix(DATASET_PIN)? {
    // A pin whose artifact the store lost is left out: the page lists what can be read.
    if let Some(artifact) = store.get(&key)? {
      found.push((key, DatasetIndex::read(&artifact.dir)?));
    }
  }

  Ok(found)
}

/// The dataset `id` names in `store`.
///
/// # Errors
///
/// [`ApiError::NotFound`](crate::api::ApiError::NotFound) when `id` is not a dataset id or no dataset is pinned
/// under it, and the IR's errors for one that does not open.
pub(super) fn dataset(store: &Store, id: &str) -> Result<(Key, Dataset), DashError> {
  let none = || missing(format!("no dataset `{id}` is built in this store"));
  let parsed = DatasetId::try_from(id).map_err(|_| none())?;

  Dataset::pinned(store, &parsed)?.ok_or_else(none)
}

/// The recording `at` names: by its [`name`], or by its key or a unique prefix of it.
///
/// # Errors
///
/// [`ApiError::NotFound`](crate::api::ApiError::NotFound) for an unknown dataset or recording, and the IR's errors
/// for one that does not open.
pub(super) fn open(store: &Store, at: route::Recording<'_>) -> Result<Opened, DashError> {
  let (key, dataset) = dataset(store, at.dataset)?;
  let wanted = at.recording;

  let mut matching = dataset
    .index()
    .recordings
    .iter()
    .filter(|entry| name(&entry.id) == wanted || entry.key.to_hex().starts_with(&wanted.to_ascii_lowercase()));

  let entry = match (matching.next(), matching.next()) {
    (Some(entry), None) => entry.clone(),
    (Some(_), Some(_)) => {
      return Err(missing(format!(
        "`{wanted}` names several recordings of `{}`",
        at.dataset
      )));
    }
    (None, _) => return Err(missing(format!("`{}` has no recording `{wanted}`", at.dataset))),
  };

  let recording = dataset.recording(store, &entry)?;

  Ok(Opened {
    key,
    dataset,
    entry,
    recording,
  })
}
