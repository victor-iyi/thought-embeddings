//! `fetch`: the download of what the store lacks.

use std::fs;
use std::path::{Path, PathBuf};

use the_ingest::{RemoteFile, fetch_files};
use the_store::{Cancel, Store, areas};
use tracing::{info, info_span};

use super::state::{ModelState, status};
use super::{HubOptions, publish};
use crate::HubError;
use crate::api::resolve_url;
use crate::source::{ModelEntry, ModelSource, SourceFile, endpoint_host, sha256_hex};

/// Where the partial files of one repository's commit wait, so an interrupted fetch resumes there.
fn partial_dir(store: &Store, source: &ModelSource) -> Result<PathBuf, HubError> {
  let name = sha256_hex(
    format!(
      "{}\n{}\n{}",
      endpoint_host(&source.endpoint),
      source.repo,
      source.revision
    )
    .as_bytes(),
  );

  Ok(store.local(areas::DOWNLOADS)?.join(name))
}

/// Downloads the missing files of each entry; the only function that reaches the network for weights.
///
/// Each file is requested at `resolve/<commit>/<path>`, ranged and resumable, and checked against the registry's size
/// and SHA-256 as bytes arrive. A partial download waits under the store's `downloads` area and moves into the
/// artifact by rename once its checksum matches; a file that fails its checksum publishes nothing. Files already in
/// the store are not requested. Only the files an entry lists are fetched.
///
/// # Errors
///
/// [`HubError::Unpinned`] if a missing file has no SHA-256 in the registry, [`HubError::Ingest`] if a download fails
/// (a checksum mismatch among them), [`HubError::Store`] if an artifact cannot be published, and
/// [`HubError::Cancelled`] if `cancel` fires; partial files stay, and a rerun resumes them.
///
/// # Examples
///
/// ```
/// use the_store::{Cancel, Store, areas};
///
/// let registry = the_hub::testing::registry();
/// let entry = registry.get("tiny-encoder")?;
///
/// let server = the_hub::testing::hub(the_hub::testing::files());
/// let options = the_hub::testing::options(&server);
///
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
///
/// let states = the_hub::fetch::fetch(&store, &[entry], &options, &Cancel::new())?;
///
/// assert!(states[0].complete());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn fetch(
  store: &Store,
  entries: &[&ModelEntry],
  options: &HubOptions,
  cancel: &Cancel,
) -> Result<Vec<ModelState>, HubError> {
  let mut states = Vec::with_capacity(entries.len());

  // One entry after another: each call to the engine already runs its files side by side.
  for entry in entries {
    cancel.check()?;

    let before = status(store, entry)?;

    if before.missing() > 0 {
      download(store, entry, &before, options, cancel)?;
    }

    states.push(status(store, entry)?);
  }

  Ok(states)
}

/// Downloads the files `before` lists as missing, and publishes each.
fn download(
  store: &Store,
  entry: &ModelEntry,
  before: &ModelState,
  options: &HubOptions,
  cancel: &Cancel,
) -> Result<(), HubError> {
  let source = &entry.source;
  let base = options.base(&source.endpoint);

  let missing: Vec<&SourceFile> = before
    .files
    .iter()
    .filter(|file| !file.present)
    .filter_map(|state| source.file(&state.path))
    .collect();

  if let Some(file) = missing.iter().find(|file| file.sha256.is_empty()) {
    return Err(HubError::Unpinned {
      name: entry.name.clone(),
      path: file.path.clone(),
    });
  }

  let span = info_span!("hub_fetch", model = %entry.name, files = missing.len());
  let _entered = span.enter();

  let dest = partial_dir(store, source)?;
  fs::create_dir_all(&dest).map_err(|source| HubError::io(&dest, source))?;

  let remote: Vec<RemoteFile> = missing
    .iter()
    .map(|file| RemoteFile {
      path: file.path.clone(),
      url: resolve_url(base, &source.repo, &source.revision, &file.path),
      bytes: Some(file.bytes),
      sha256: Some(file.sha256.clone()),
    })
    .collect();

  info!(bytes = before.missing_bytes(), "downloading the missing files");

  let obtained = fetch_files(&remote, &dest, &options.transport(), cancel)?;

  for (file, got) in missing.iter().zip(obtained) {
    cancel.check()?;

    let (_, outcome) = publish(store, source, file, got.path.clone(), false, Some(got.blake3))?;

    info!(path = %file.path, ?outcome, "published");

    // A file another process published first is still in the download folder; it has no use now.
    let _ = fs::remove_file(&got.path);
  }

  prune(&dest);

  Ok(())
}

/// Removes the empty folders of a finished download, the folder itself last; folders with files stay.
fn prune(dir: &Path) {
  let Ok(listing) = fs::read_dir(dir) else {
    return;
  };

  for item in listing.flatten() {
    if item.file_type().is_ok_and(|kind| kind.is_dir()) {
      prune(&item.path());
    }
  }

  // Fails while anything is left in it, which is what is wanted.
  let _ = fs::remove_dir(dir);
}
