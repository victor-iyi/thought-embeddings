//! What of a model is in the store.

use std::borrow::Borrow;

use serde::Serialize;
use the_store::{Key, Store};

use crate::HubError;
use crate::source::{ModelEntry, file_recipe};

/// One file of a model, and whether the store holds it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FileState {
  /// Its path in the repository.
  pub path: String,
  /// Its size in bytes, as the registry says.
  pub bytes: u64,
  /// The key of its artifact; `None` while the registry holds no checksum for it.
  pub key: Option<Key>,
  /// Whether the store holds the artifact.
  pub present: bool,
}

/// What of one model is in the store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelState {
  /// The entry's name.
  pub name: String,
  /// Each file, in the registry's order.
  pub files: Vec<FileState>,
}

impl ModelState {
  /// Whether the entry lists files and every one is in the store.
  #[must_use]
  pub fn complete(&self) -> bool {
    !self.files.is_empty() && self.files.iter().all(|file| file.present)
  }

  /// How many files are not in the store.
  #[must_use]
  pub fn missing(&self) -> usize {
    self.files.iter().filter(|file| !file.present).count()
  }

  /// The size of the files that are not in the store.
  #[must_use]
  pub fn missing_bytes(&self) -> u64 {
    self
      .files
      .iter()
      .filter(|file| !file.present)
      .map(|file| file.bytes)
      .sum()
  }

  /// The command that downloads what is missing.
  #[must_use]
  pub fn fetch_command(&self) -> String {
    format!("the models fetch {}", self.name)
  }

  /// `Ok` when every file is in the store, else the error that names the command and the size to download.
  ///
  /// # Errors
  ///
  /// [`HubError::NotFetched`] if a file is missing.
  pub fn require_complete(&self) -> Result<(), HubError> {
    if self.complete() {
      return Ok(());
    }

    Err(HubError::NotFetched {
      name: self.name.clone(),
      files: self.missing(),
      bytes: self.missing_bytes(),
    })
  }
}

/// The files of `entry` that are in the store, with their keys. Reads no network.
///
/// # Errors
///
/// [`HubError::Store`] if a key cannot be made.
///
/// # Examples
///
/// ```
/// let registry = the_hub::testing::registry();
/// let entry = registry.get("tiny-encoder")?;
///
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
///
/// let state = the_hub::fetch::status(&store, entry)?;
///
/// assert!(!state.complete());
/// assert_eq!(state.missing(), entry.source.files.len());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn status(store: &Store, entry: &ModelEntry) -> Result<ModelState, HubError> {
  let files = entry
    .source
    .files
    .iter()
    .map(|file| {
      let key = if file.sha256.is_empty() {
        None
      } else {
        Some(file_recipe(&entry.source, file)?.key())
      };

      Ok(FileState {
        path: file.path.clone(),
        bytes: file.bytes,
        present: key.as_ref().is_some_and(|key| store.contains(key)),
        key,
      })
    })
    .collect::<Result<Vec<_>, HubError>>()?;

  Ok(ModelState {
    name: entry.name.clone(),
    files,
  })
}

/// [`status`] of each entry, in order: what a fetch plans from, asked once per entry. Reads no network.
///
/// Takes `&[ModelEntry]` and `&[&ModelEntry]` alike.
///
/// # Errors
///
/// As [`status`], for the first entry that fails.
///
/// # Examples
///
/// ```
/// let registry = the_hub::testing::registry();
///
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
///
/// let states = the_hub::fetch::status_many(&store, registry.entries())?;
///
/// assert_eq!(states.len(), registry.entries().len());
/// assert_eq!(states[0], the_hub::fetch::status(&store, &registry.entries()[0])?);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn status_many<E: Borrow<ModelEntry>>(store: &Store, entries: &[E]) -> Result<Vec<ModelState>, HubError> {
  entries.iter().map(|entry| status(store, entry.borrow())).collect()
}

#[cfg(all(test, feature = "testing"))]
mod tests {
  use the_store::Store;

  use super::{status, status_many};

  #[test]
  fn status_many_equals_status_per_entry() -> Result<(), Box<dyn std::error::Error>> {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path().join("store"))?;
    let registry = crate::testing::registry();
    let entries = registry.entries();

    let each: Vec<_> = entries
      .iter()
      .map(|entry| status(&store, entry))
      .collect::<Result<_, _>>()?;
    let borrowed: Vec<_> = entries.iter().collect();

    assert_eq!(status_many(&store, entries)?, each);
    assert_eq!(status_many(&store, &borrowed)?, each);

    Ok(())
  }
}
