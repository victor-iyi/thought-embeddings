//! An opened dataset artifact: its index and merged texts, and its recordings opened from the store.

use std::path::{Path, PathBuf};

use the_store::{FileEntry, Key, Store};

use super::index::{DatasetIndex, RecordingEntry, level_counts};
use crate::error::IrError;
use crate::ids::DatasetId;
use crate::json::write_json;
use crate::layout::DATASET_JSON;
use crate::recording::Recording;
use crate::text::TextTable;

/// The pin naming dataset `dataset`'s current THE-IR index: `dataset.<dataset>`, as [`DatasetId::pin`] names it.
///
/// # Examples
///
/// ```
/// use the_ir::DatasetId;
///
/// assert_eq!(the_ir::dataset_pin(&DatasetId::from_static("alice-eeg")), "dataset.alice-eeg");
/// ```
#[must_use]
pub fn dataset_pin(dataset: &DatasetId) -> String {
  dataset.pin()
}

/// A dataset artifact, opened for reading: its index and merged texts; recordings open on demand from the store.
///
/// [`Dataset::pinned`] finds a dataset by name in a store; [`Dataset::open`] opens one from its directory.
///
/// See the [`DatasetBuilder`](crate::DatasetBuilder) example, which builds a dataset, opens it and opens one of its
/// recordings from the store.
#[derive(Debug)]
pub struct Dataset {
  /// The artifact directory.
  dir: PathBuf,
  /// The parsed [`DATASET_JSON`].
  index: DatasetIndex,
  /// Every text of every recording, read in place from its two mapped files.
  texts: TextTable,
}

impl Dataset {
  /// Opens the dataset artifact in `dir`, checking that its text tables hold what the index counts.
  ///
  /// The texts are checked as [`TextTable::read`] checks them and stay mapped: nothing is copied. A caller that needs
  /// only the index reads it with [`DatasetIndex::read`], which touches no text. As for [`TextTable::read`], call
  /// this from a thread-pool worker only while holding no lock.
  ///
  /// See the [`DatasetBuilder`](crate::DatasetBuilder) example.
  ///
  /// # Errors
  ///
  /// [`IrError::Io`] or [`IrError::Json`] if [`DATASET_JSON`] cannot be read, [`IrError::Version`] for another IR
  /// version, [`IrError::Invalid`] or [`IrError::Store`] if the text tables do not read, and [`IrError::Invalid`]
  /// if they disagree with the index's per-level counts.
  pub fn open(dir: impl AsRef<Path>) -> Result<Self, IrError> {
    let dir = dir.as_ref();
    let index = DatasetIndex::read(dir)?;
    let texts = TextTable::read(dir)?;
    let counted = level_counts(&texts);

    if counted != index.texts {
      return Err(IrError::invalid(
        dir,
        format!("{DATASET_JSON} counts texts {:?}, the tables {counted:?}", index.texts),
      ));
    }

    Ok(Self {
      dir: dir.to_path_buf(),
      texts,
      index,
    })
  }

  /// The dataset's artifact directory.
  ///
  /// See the [`DatasetBuilder`](crate::DatasetBuilder) example.
  #[must_use]
  pub fn dir(&self) -> &Path {
    &self.dir
  }

  /// The index: card, recordings, capabilities and counts.
  ///
  /// See the [`DatasetBuilder`](crate::DatasetBuilder) example.
  #[must_use]
  pub fn index(&self) -> &DatasetIndex {
    &self.index
  }

  /// Every text of every recording, merged, looked up in place in the mapped text files.
  ///
  /// See the [`DatasetBuilder`](crate::DatasetBuilder) example.
  #[must_use]
  pub fn texts(&self) -> &TextTable {
    &self.texts
  }

  // A dataset's verification is settled after it is built (a parity check runs later, or runs again). Its recordings
  // are then the same, so the index and the texts are too: only the two fields change, and no recording is opened.
  /// Writes this dataset into `dir` again with another verification, and returns the index with the files' entries.
  ///
  /// The files are byte for byte the ones [`DatasetBuilder::finish`](crate::DatasetBuilder::finish) writes from the
  /// same card and recordings, given this `verified` and `verification`. No recording is opened. `dir` must be
  /// another directory than the one this dataset was opened from.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if `dir` is this dataset's own directory, [`IrError::Store`] if a file cannot be written,
  /// and [`IrError::Json`] if the index cannot be serialised.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Dataset, DatasetBuilder, Recording};
  /// use the_store::Key;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let [recording, built, checked] = ["recording", "built", "checked"].map(|name| root.path().join(name));
  ///
  /// for dir in [&recording, &built, &checked] {
  ///   std::fs::create_dir_all(dir)?;
  /// }
  ///
  /// the_ir::testing::reading(&recording, "S1", "Hello world", true)?;
  /// let mut builder = DatasetBuilder::new(the_ir::testing::card());
  /// builder.add(Key::from_bytes([1; 32]), &Recording::open(&recording)?)?;
  /// builder.finish(&built, false, "not checked yet")?;
  ///
  /// // Later a parity check passes: the same dataset, stated as verified.
  /// let (index, entries) = Dataset::open(&built)?.restate(&checked, true, "every unit matched")?;
  /// assert!(index.verified);
  /// assert_eq!(entries.len(), 3, "the two text files and the index");
  ///
  /// let restated = Dataset::open(&checked)?;
  /// assert_eq!(restated.index(), &index);
  /// assert_eq!(restated.index().recordings, Dataset::open(&built)?.index().recordings);
  /// # Ok(())
  /// # }
  /// ```
  pub fn restate(
    &self,
    dir: &Path,
    verified: bool,
    verification: &str,
  ) -> Result<(DatasetIndex, Vec<FileEntry>), IrError> {
    let index = DatasetIndex {
      verified,
      verification: verification.to_owned(),
      ..self.index.clone()
    };

    // The files in the builder's order: the texts, then the index.
    let mut entries = self.texts.write(dir)?;
    entries.push(write_json(dir, DATASET_JSON, &index)?);

    Ok((index, entries))
  }

  /// Opens the dataset that `store` pins under [`DatasetId::pin`]: how a reader finds a dataset by name.
  ///
  /// Returns the index artifact's key with the opened dataset, or `None` if the dataset was never built (there is no
  /// such pin).
  ///
  /// # Errors
  ///
  /// [`IrError::Lost`] if the pin names an artifact the store no longer holds, [`IrError::Store`] if the store fails,
  /// and as [`Dataset::open`] otherwise.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Dataset, DatasetBuilder, DatasetId};
  /// use the_store::{Determinism, Key, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path().join("store"))?;
  /// let demo = DatasetId::from_static("demo");
  /// assert!(Dataset::pinned(&store, &demo)?.is_none(), "never built");
  ///
  /// // One recording of the `demo` dataset; a real key comes from the recording's recipe.
  /// let recording_dir = tempfile::tempdir()?;
  /// let recording = the_ir::testing::one_trial(recording_dir.path())?;
  ///
  /// // The index is a store artifact, and the pin gives it the dataset's name.
  /// let recipe = Recipe::new("doc.dataset", Producer::built_in("doc", "1"));
  /// store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
  ///   let mut builder = DatasetBuilder::new(the_ir::testing::card());
  ///   builder.add(Key::from_bytes([1; 32]), &recording)?;
  ///
  ///   Ok(builder.finish(dir, false, "synthetic")?.1)
  /// })?;
  /// store.pin(&demo.pin(), &recipe.key())?;
  ///
  /// let (key, dataset) = Dataset::pinned(&store, &demo)?.ok_or("pinned just above")?;
  /// assert_eq!((key, dataset.index().card.id.as_str()), (recipe.key(), "demo"));
  /// # Ok(())
  /// # }
  /// ```
  pub fn pinned(store: &Store, dataset: &DatasetId) -> Result<Option<(Key, Self)>, IrError> {
    let pin = dataset.pin();

    let Some(key) = store.pinned(&pin)? else {
      return Ok(None);
    };

    let artifact = store.get(&key)?.ok_or(IrError::Lost { pin, key })?;

    Ok(Some((key, Self::open(&artifact.dir)?)))
  }

  /// Opens the recording `entry` names from `store`, and checks it as [`Recording::open`] does.
  ///
  /// `entry` is one of [`DatasetIndex::recordings`], and `store` the store that holds the recording artifacts. See
  /// the [`DatasetBuilder`](crate::DatasetBuilder) example.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the store no longer holds it, [`IrError::Store`] if the store cannot be read, and as
  /// [`Recording::open`] otherwise.
  pub fn recording(&self, store: &Store, entry: &RecordingEntry) -> Result<Recording, IrError> {
    let artifact = store
      .get(&entry.key)?
      .ok_or_else(|| IrError::invalid(&self.dir, format!("recording {} is not in the store", entry.key)))?;

    // Checked in full although the index was built from a recording that passed: the check is one pass over mapped
    // tables on every core, and it is what lets every accessor and every reader index a row without checking it.
    Recording::open(artifact.dir)
  }
}
