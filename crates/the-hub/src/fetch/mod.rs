//! Downloads of pinned files into `hub.file` artifacts.
//!
//! `fetch` is the only function that reaches the network for weights. It downloads the files of its entries that
//! the store lacks, as one work list, checks each against the registry's size and SHA-256 as the bytes arrive, and
//! publishes each as an artifact whose key the registry alone determines, as soon as it is checked. [`add`] imports the same files from a folder, and [`verify`]
//! hashes the stored ones again. Nothing here runs by itself: the owner calls it.

mod add;
#[cfg(feature = "net")]
mod download;
#[cfg_attr(
  not(feature = "net"),
  expect(
    dead_code,
    reason = "the Hub's base and the download settings are read by `pin` and `fetch` alone"
  )
)]
mod options;
mod snapshot;
mod state;
mod verify;

pub use add::add;
#[cfg(feature = "net")]
pub(crate) use download::fetch_core;
#[cfg(feature = "net")]
pub use download::{fetch, fetch_async, fetch_planned};
pub use options::{ENDPOINT_ENV, HubOptions, Secret, TOKEN_ENV};
pub use snapshot::Snapshot;
pub use state::{FileState, ModelState, status, status_many};
pub use verify::verify;

use std::fs::{self, File};
use std::io;
use std::path::PathBuf;

use the_store::{Artifact, Determinism, FileEntry, FileWriter, Key, Outcome, Store};

use crate::HubError;
use crate::source::{ModelSource, SourceFile, file_recipe};

/// Publishes `from` as the artifact of `file`: moved into the artifact's staging folder by rename, or, with
/// `keep_source`, copied there.
///
/// If the artifact is already in the store (another process finished first) `from` is left for the caller to remove.
/// A copy is hashed as it is written, so the copied file is read once. A renamed file whose BLAKE3 the caller passes
/// (the download engine hashed it as it streamed) is not read at all; without one, the store hashes it once the
/// producer returns.
pub(crate) fn publish(
  store: &Store,
  source: &ModelSource,
  file: &SourceFile,
  from: PathBuf,
  keep_source: bool,
  blake3: Option<Key>,
) -> Result<(Artifact, Outcome), HubError> {
  let recipe = file_recipe(source, file)?;
  let relative = file.path.clone();

  let made = store.get_or_create_prehashed(&recipe, Determinism::Exact, move |staging| {
    // Only a regular file goes into an artifact, never a link someone left at the path.
    if !fs::symlink_metadata(&from)?.is_file() {
      return Err(format!("{} is not a regular file", from.display()).into());
    }

    if keep_source {
      #[cfg(feature = "testing")]
      crate::testing::count_source_bytes(fs::metadata(&from)?.len());

      let mut writer = FileWriter::create(staging, &relative)?;

      io::copy(&mut File::open(&from)?, &mut writer)?;

      return Ok(vec![writer.finish()?]);
    }

    let to = staging.join(&relative);

    if let Some(parent) = to.parent() {
      fs::create_dir_all(parent)?;
    }

    if fs::rename(&from, &to).is_err() {
      // The folders are on different filesystems: copy, then drop the original.
      fs::copy(&from, &to)?;
      fs::remove_file(&from)?;
    }

    // The store checks the size of a file it is handed the hash of, and reads nothing.
    Ok(blake3.map_or_else(Vec::new, |blake3| {
      vec![FileEntry {
        path: relative,
        bytes: file.bytes,
        blake3,
      }]
    }))
  })?;

  Ok(made)
}

#[cfg(all(test, feature = "net"))]
mod tests;
