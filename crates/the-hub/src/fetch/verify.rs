//! `verify`: the stored files hashed again.

use sha2::{Digest as _, Sha256};
use the_store::{Cancel, Store};
use tracing::info;

use super::state::{ModelState, status};
use crate::HubError;
use crate::source::ModelEntry;

/// Hashes the stored files of `entry` again and compares them with the registry.
///
/// Each stored file is read once and checked twice: the store re-hashes it against its own manifest, and the same
/// bytes give its SHA-256, compared with the registry's (a file pulled from a remote tier was not checked against the
/// registry here). A file that is not in the store is not an error here; the returned state says so. Reads no
/// network.
///
/// # Errors
///
/// [`HubError::Store`] if the store finds a file corrupt (it moves the artifact aside, so the next fetch makes it
/// again), [`HubError::Size`] or [`HubError::Checksum`] if a stored file is not what the registry names,
/// and [`HubError::Cancelled`] if `cancel` fires.
///
/// # Examples
///
/// ```
/// use the_store::{Cancel, Store};
///
/// let registry = the_hub::testing::registry();
/// let entry = registry.get("tiny-encoder")?;
///
/// let folder = tempfile::tempdir()?;
/// the_hub::testing::write_files(folder.path())?;
///
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// the_hub::fetch::add(&store, entry, folder.path(), &Cancel::new())?;
///
/// assert!(the_hub::fetch::verify(&store, entry, &Cancel::new())?.complete());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn verify(store: &Store, entry: &ModelEntry, cancel: &Cancel) -> Result<ModelState, HubError> {
  let state = status(store, entry)?;

  // Kept one file after another: each piece of a file is already hashed by BLAKE3 on every core (beside its
  // SHA-256), so files side by side would only compete for the same cores and the same disk.
  for file in state.files.iter().filter(|file| file.present) {
    cancel.check()?;

    let Some(key) = &file.key else { continue };
    let Some(source) = entry.source.file(&file.path) else {
      continue;
    };

    // One read: the store hashes each piece against its manifest and hands the same piece to the SHA-256.
    let mut sha256 = Sha256::new();
    let mut bytes = 0_u64;

    let artifact = store.verify_feeding(key, cancel, |stored, piece| {
      if stored.path == file.path {
        sha256.update(piece);
        bytes += piece.len() as u64;
      }
    })?;

    let path = artifact.path(&file.path)?;
    let sha256 = the_ingest::fetch::hex(&sha256.finalize());

    if bytes != source.bytes {
      return Err(HubError::Size {
        path,
        expected: source.bytes,
        actual: bytes,
      });
    }

    if !sha256.eq_ignore_ascii_case(&source.sha256) {
      return Err(HubError::Checksum {
        path,
        expected: source.sha256.clone(),
        actual: sha256,
      });
    }

    info!(path = %file.path, "verified");
  }

  Ok(state)
}
