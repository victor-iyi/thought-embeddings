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
mod tests {
  use std::fs;

  use the::ingest::{dataset_pin, pinned_index};
  use the::ir::layout::{DATASET_JSON, RECORDING_JSON};
  use the::ir::{Dataset, IR_VERSION, IrError, Recording};
  use the::store::{BoxError, Determinism, Recipe};
  use the::view::testing;

  use super::*;

  /// What each test returns: its first error fails it.
  type TestResult = Result<(), Box<dyn std::error::Error>>;

  /// A scratch store holding the synthetic `reading` dataset, pinned.
  fn reading() -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    testing::reading(&store, "reading")?;

    Ok((root, store))
  }

  #[test]
  fn the_index_read_alone_is_the_one_an_opened_dataset_holds() -> TestResult {
    let (_root, store) = reading()?;
    let (key, index) = pinned_index(&store, "reading")?.ok_or("the dataset is pinned")?;
    let (opened_key, opened) = Dataset::pinned(&store, "reading")?.ok_or("the dataset is pinned")?;

    assert_eq!(key, opened_key);
    assert_eq!(&index, opened.index());
    assert!(pinned_index(&store, "never-built")?.is_none());

    Ok(())
  }

  #[test]
  fn a_description_read_alone_is_the_one_an_opened_recording_holds() -> TestResult {
    let (_root, store) = reading()?;
    let (_, dataset) = Dataset::pinned(&store, "reading")?.ok_or("the dataset is pinned")?;

    for entry in &dataset.index().recordings {
      let opened = dataset.recording(&store, entry)?;

      assert_eq!(&recording_meta(&store, entry)?, opened.meta());
    }

    Ok(())
  }

  #[test]
  fn each_description_is_read_from_its_one_file_with_no_table_or_text_beside_it() -> TestResult {
    let (_root, store) = reading()?;
    let (_, index) = pinned_index(&store, "reading")?.ok_or("the dataset is pinned")?;
    let entry = index.recordings.first().ok_or("a recording")?;
    let meta = recording_meta(&store, entry)?;

    // Artifacts holding a description and nothing else: opening either as a dataset or a recording fails for want
    // of its tables, so a description that reads back was read alone.
    let alone = |name: &'static str, bytes: Vec<u8>| -> Result<_, Box<dyn std::error::Error>> {
      let recipe = Recipe::new("test.description-alone", the::store::producer!("the-cli/test", 1)).params(&name)?;

      let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| -> Result<(), BoxError> {
        fs::write(dir.join(name), &bytes)?;
        Ok(())
      })?;

      Ok(artifact)
    };

    let dataset = alone(DATASET_JSON, serde_json::to_vec(&index)?)?;
    store.pin(&dataset_pin("alone"), &dataset.key())?;

    assert_eq!(pinned_index(&store, "alone")?, Some((dataset.key(), index.clone())));

    assert!(
      Dataset::pinned(&store, "alone").is_err(),
      "opening it reads its texts too"
    );

    let recording = alone(RECORDING_JSON, serde_json::to_vec(&meta)?)?;

    let moved = RecordingEntry {
      key: recording.key(),
      ..entry.clone()
    };

    assert_eq!(recording_meta(&store, &moved)?, meta);

    assert!(
      Recording::open(&recording.dir).is_err(),
      "opening it maps its tables too"
    );

    Ok(())
  }

  #[test]
  fn a_pin_or_an_entry_naming_a_lost_artifact_says_which_key_is_missing() -> TestResult {
    let (_root, store) = reading()?;
    let (key, index) = pinned_index(&store, "reading")?.ok_or("the dataset is pinned")?;
    let entry = index.recordings.first().ok_or("a recording")?;

    // Tampered, so the store's verified read quarantines both and reports them absent.
    for (artifact, file) in [(key, DATASET_JSON), (entry.key, RECORDING_JSON)] {
      let held = store.get(&artifact)?.ok_or("held")?;
      fs::write(held.dir.join(file), "tampered")?;
    }

    assert!(matches!(
      pinned_index(&store, "reading"),
      Err(IngestError::LostIndex(missing)) if missing == key
    ));

    assert!(matches!(
      recording_meta(&store, entry),
      Err(IngestError::MissingArtifact(missing)) if missing == entry.key
    ));

    Ok(())
  }

  #[test]
  fn a_pinned_index_of_another_ir_version_is_refused_naming_both_versions() -> TestResult {
    let (_root, store) = reading()?;
    let (_, mut index) = pinned_index(&store, "reading")?.ok_or("the dataset is pinned")?;
    index.ir_version = IR_VERSION + 1;

    let recipe = Recipe::new("test.other-version", the::store::producer!("the-cli/test", 1));

    let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| -> Result<(), BoxError> {
      fs::write(dir.join(DATASET_JSON), serde_json::to_vec(&index)?)?;
      Ok(())
    })?;

    store.pin(&dataset_pin("newer"), &artifact.key())?;

    match pinned_index(&store, "newer") {
      Err(IngestError::Ir(IrError::Version { at, found, expected })) => {
        assert_eq!(
          (at, found, expected),
          (artifact.dir.clone(), IR_VERSION + 1, IR_VERSION)
        );
      }
      other => return Err(format!("expected a version error, got {other:?}").into()),
    }

    Ok(())
  }
}
