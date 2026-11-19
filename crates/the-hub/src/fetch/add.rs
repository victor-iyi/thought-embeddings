//! `add`: the files of a model that are already on disk.

use the_store::Store;
use tracing::info;

use super::publish;
use super::state::{ModelState, status};
use crate::HubError;
use crate::source::{ModelEntry, regular_file, sha256_file};

/// Imports the files of `entry` from `dir`, under the keys [`fetch`](super::fetch) would give them.
///
/// Each file is read once and checked against the registry's size and SHA-256 before anything is published, so a
/// wrong file publishes nothing. The folder's files are copied, never moved or linked. A file the store already
/// holds is not read.
///
/// # Errors
///
/// [`HubError::Unpinned`] if a file has no SHA-256 in the registry, [`HubError::NotRegular`] if a path is a link or a
/// folder, [`HubError::Io`] if a file is missing, [`HubError::Size`] or [`HubError::Checksum`] if a file is not the
/// one the registry names, and [`HubError::Store`] if an artifact cannot be published.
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
/// assert!(the_hub::fetch::add(&store, entry, folder.path())?.complete());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn add(store: &Store, entry: &ModelEntry, dir: &std::path::Path) -> Result<ModelState, HubError> {
  let before = status(store, entry)?;

  // Check every file first: nothing is published unless all of them are the ones the registry names.
  let mut checked = Vec::new();

  for file in &entry.source.files {
    if file.sha256.is_empty() {
      return Err(HubError::Unpinned {
        name: entry.name.clone(),
        path: file.path.clone(),
      });
    }

    let present = before
      .files
      .iter()
      .any(|state| state.path == file.path && state.present);

    if present {
      continue;
    }

    let path = regular_file(dir, &file.path)?;
    let (bytes, sha256) = sha256_file(&path)?;

    if bytes != file.bytes {
      return Err(HubError::Size {
        path,
        expected: file.bytes,
        actual: bytes,
      });
    }

    if !sha256.eq_ignore_ascii_case(&file.sha256) {
      return Err(HubError::Checksum {
        path,
        expected: file.sha256.clone(),
        actual: sha256,
      });
    }

    checked.push((file, path));
  }

  for (file, path) in checked {
    // The key is the registry's, so these bytes land where a download of them would.
    let (_, outcome) = publish(store, &entry.source, file, path, true, None)?;

    info!(path = %file.path, ?outcome, "added");
  }

  status(store, entry)
}
