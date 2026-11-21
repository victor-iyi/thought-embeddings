//! A view over the artifacts of one model's files.

use std::collections::BTreeMap;
use std::path::PathBuf;

use the_store::{Artifact, Store};

use super::state::status;
use crate::HubError;
use crate::source::ModelEntry;

/// A snapshot view over an entry's file artifacts: path -> artifact.
///
/// It exists only when every file is in the store, so a loader never meets a half-present model. Weights are read in
/// place from the artifact; nothing is copied.
#[derive(Debug)]
pub struct Snapshot {
  /// The entry's name.
  name: String,
  /// Each file's artifact, by its path in the repository.
  files: BTreeMap<String, Artifact>,
}

impl Snapshot {
  /// Opens the artifacts of `entry`'s files.
  ///
  /// # Errors
  ///
  /// [`HubError::NotFetched`] if any file is missing (the error names the fetch command and the size), and
  /// [`HubError::Store`] if an artifact cannot be read.
  ///
  /// # Examples
  ///
  /// ```
  /// let registry = the_hub::testing::registry();
  /// let entry = registry.get("tiny-encoder")?;
  ///
  /// let folder = tempfile::tempdir()?;
  /// the_hub::testing::write_files(folder.path())?;
  ///
  /// let root = tempfile::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  ///
  /// assert!(the_hub::fetch::Snapshot::open(&store, entry).is_err(), "nothing is here yet");
  ///
  /// the_hub::fetch::add(&store, entry, folder.path(), &the_store::Cancel::new())?;
  /// let snapshot = the_hub::fetch::Snapshot::open(&store, entry)?;
  ///
  /// assert!(snapshot.path("config.json")?.is_file());
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn open(store: &Store, entry: &ModelEntry) -> Result<Self, HubError> {
    let state = status(store, entry)?;
    state.require_complete()?;

    let mut files = BTreeMap::new();

    for file in &state.files {
      let artifact = file
        .key
        .as_ref()
        .and_then(|key| store.get(key).transpose())
        .transpose()?
        .ok_or_else(|| HubError::NotFetched {
          name: entry.name.clone(),
          files: 1,
          bytes: file.bytes,
        })?;

      files.insert(file.path.clone(), artifact);
    }

    Ok(Self {
      name: entry.name.clone(),
      files,
    })
  }

  /// The artifact that holds `path`.
  ///
  /// # Errors
  ///
  /// [`HubError::NoSuchFile`] if the entry lists no such file.
  pub fn file(&self, path: &str) -> Result<&Artifact, HubError> {
    self.files.get(path).ok_or_else(|| HubError::NoSuchFile {
      name: self.name.clone(),
      path: path.to_owned(),
    })
  }

  /// Where the bytes of `path` are on disk, inside its artifact.
  ///
  /// # Errors
  ///
  /// [`HubError::NoSuchFile`] if the entry lists no such file.
  pub fn path(&self, path: &str) -> Result<PathBuf, HubError> {
    Ok(self.file(path)?.path(path)?)
  }

  /// The paths of every file, sorted.
  pub fn paths(&self) -> impl Iterator<Item = &str> {
    self.files.keys().map(String::as_str)
  }
}
