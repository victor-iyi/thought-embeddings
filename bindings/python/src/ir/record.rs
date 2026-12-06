//! The records `thought_embeddings.ir` hands Python: a recording's description and a dataset's index, each with the
//! artifact directories beside its own fields, serialised straight to Python objects with no JSON tree between.
//!
//! # Examples
//!
//! Shown in use by
//! `tests/data/test_ir.py::test_each_ir_record_is_its_json_file_with_its_directories_and_sorted_keys`, which
//! reads them through `open_recording`, `open_dataset` and `dataset_index`.

use std::borrow::Cow;
use std::path::{Path, PathBuf};

use serde::Serialize;
use serde::ser::{SerializeMap, Serializer};
use the::ir::{Dataset, DatasetIndex, RecordingEntry};
use the::store::Key;

/// A record with the artifact directory it was read from beside its own fields, as `root`.
///
/// # Examples
///
/// Shown through `open_recording`: `open_recording(path)['root']` is `path`'s directory.
#[derive(Serialize)]
pub(super) struct Rooted<'a, T> {
  /// The record's own fields.
  #[serde(flatten)]
  record: &'a T,
  /// The directory, as Python reads a path.
  root: Cow<'a, str>,
}

impl<'a, T> Rooted<'a, T> {
  /// `record`, read from `dir`.
  ///
  /// # Examples
  ///
  /// Shown through `open_dataset`: `open_dataset(path)['root']` is `path`.
  pub(super) fn new(record: &'a T, dir: &'a Path) -> Self {
    Self {
      record,
      root: dir.to_string_lossy(),
    }
  }
}

/// A dataset index as Python reads it: its key as `key`, its directory as `root`, and each recording's artifact
/// directory as that entry's `root`.
///
/// # Examples
///
/// Shown through `dataset_index`: `dataset_index(store, 'zuco1')['recordings'][0]['root']` is a directory of the
/// store.
pub(super) struct DatasetRecord<'a> {
  /// The dataset artifact's key.
  pub(super) key: Key,
  /// The index.
  pub(super) index: &'a DatasetIndex,
  /// The dataset's directory.
  pub(super) dir: &'a Path,
  /// Each recording's directory, in the index's order.
  pub(super) roots: &'a [PathBuf],
}

impl Serialize for DatasetRecord<'_> {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    // Destructured whole, so a field the index gains fails to compile here rather than go missing in Python. Each
    // field keeps the index's own serialisation; only the recordings gain their `root`.
    let DatasetIndex {
      ir_version,
      card,
      verified,
      verification,
      recordings,
      subjects,
      tasks,
      capabilities,
      texts,
      shared_texts,
    } = self.index;
    let mut map = serializer.serialize_map(Some(12))?;

    map.serialize_entry("capabilities", capabilities)?;
    map.serialize_entry("card", card)?;
    map.serialize_entry("ir_version", ir_version)?;
    map.serialize_entry("key", &self.key)?;
    map.serialize_entry(
      "recordings",
      &Entries {
        recordings,
        roots: self.roots,
      },
    )?;
    map.serialize_entry("root", &self.dir.to_string_lossy())?;
    map.serialize_entry("shared_texts", shared_texts)?;
    map.serialize_entry("subjects", subjects)?;
    map.serialize_entry("tasks", tasks)?;
    map.serialize_entry("texts", texts)?;
    map.serialize_entry("verification", verification)?;
    map.serialize_entry("verified", verified)?;

    map.end()
  }
}

/// The recordings of an index, each with its directory as `root`, serialised as they are walked.
struct Entries<'a> {
  /// The index's recordings.
  recordings: &'a [RecordingEntry],
  /// Their directories, in the same order.
  roots: &'a [PathBuf],
}

impl Serialize for Entries<'_> {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(
      self
        .recordings
        .iter()
        .zip(self.roots)
        .map(|(entry, root)| Rooted::new(entry, root)),
    )
  }
}

/// A pinned dataset and its recordings' directories, found on a worker thread: what `dataset_index` and its Task
/// serialise once they hold the interpreter or a JSON writer.
///
/// # Examples
///
/// Shown through `dataset_index` and `start_dataset_index`, which return [`LocatedDataset::record`].
pub(super) struct LocatedDataset {
  /// The dataset artifact's key.
  pub(super) key: Key,
  /// The dataset, opened.
  pub(super) dataset: Dataset,
  /// Each recording's directory, in the index's order.
  pub(super) roots: Vec<PathBuf>,
}

impl LocatedDataset {
  /// The record Python reads.
  ///
  /// # Examples
  ///
  /// Shown through `dataset_index(store, 'zuco1')['key']`, the pinned artifact's key.
  pub(super) fn record(&self) -> DatasetRecord<'_> {
    DatasetRecord {
      key: self.key,
      index: self.dataset.index(),
      dir: self.dataset.dir(),
      roots: &self.roots,
    }
  }
}
