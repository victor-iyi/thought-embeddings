//! Uploads to a directory tier: an artifact copied into the tier's `tmp/` and renamed into place, or swapped over a
//! copy a reader found corrupt, with nothing left behind in `tmp/` when a step fails.

use std::fs;
use std::path::{Path, PathBuf};

use super::DirTier;
use crate::error::{StoreError, io};
use crate::manifest::{MANIFEST, Manifest, safe_path};
use crate::store::unique_name;

/// A directory under the tier's `tmp/` that removes itself unless it was renamed away.
struct Upload(
  /// The directory: an upload in progress, or a replaced copy on its way out.
  PathBuf,
);

impl Drop for Upload {
  fn drop(&mut self) {
    if self.0.exists() {
      let _ = fs::remove_dir_all(&self.0);
    }
  }
}

impl AsRef<Path> for Upload {
  fn as_ref(&self) -> &Path {
    &self.0
  }
}

/// Copies every file `manifest` lists from `from` to `to`, then the manifest itself.
///
/// # Arguments
///
/// * `manifest` - names the files; each path is checked with [`safe_path`] before it is joined.
/// * `from` - the artifact directory to copy from.
/// * `to` - an existing directory to copy into.
///
/// # Errors
///
/// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] for a path that may not name an artifact file, and
/// [`StoreError::Io`] if a directory cannot be created or a file copied.
pub(super) fn copy_tree(manifest: &Manifest, from: &Path, to: &Path) -> Result<(), StoreError> {
  for file in &manifest.files {
    let relative = safe_path(&file.path)?;
    let source = from.join(relative);
    let target = to.join(relative);

    if let Some(parent) = target.parent() {
      fs::create_dir_all(parent).map_err(io(parent))?;
    }

    fs::copy(&source, &target).map_err(io(&source))?;
  }

  // The manifest goes last: its presence is what marks a copy complete.
  let source = from.join(MANIFEST);
  fs::copy(&source, to.join(MANIFEST)).map_err(io(&source))?;

  Ok(())
}

impl DirTier {
  /// [`Tier::publish`](super::Tier::publish) when `replace` is false, [`Tier::replace`](super::Tier::replace) when
  /// it is true: copies the artifact in `dir` into the tier's `tmp/` and renames it into place.
  ///
  /// # Errors
  ///
  /// As [`Tier::publish`](super::Tier::publish). The upload's directory under `tmp/` is removed on every error.
  pub(super) fn upload(&self, manifest: &Manifest, dir: &Path, replace: bool) -> Result<(), StoreError> {
    let final_dir = self.object_dir(&manifest.key);
    let complete = |dir: &Path| Manifest::read_tier_copy(dir, &manifest.key).is_ok();

    if !replace && complete(&final_dir) {
      return Ok(());
    }

    let staging = Upload(self.root.join("tmp").join(unique_name(&manifest.key)));
    fs::create_dir_all(&staging).map_err(io(&staging))?;
    copy_tree(manifest, dir, staging.as_ref())?;

    if let Some(parent) = final_dir.parent() {
      fs::create_dir_all(parent).map_err(io(parent))?;
    }

    if replace {
      return self.swap(&staging, &final_dir, manifest);
    }

    if fs::rename(&staging, &final_dir).is_err() {
      // Another publisher got there first, or something else is in the way: a partial copy (no manifest) or a manifest
      // that does not describe this key. Replace either; a complete, matching copy stays (readers verify).
      if complete(&final_dir) {
        return Ok(());
      }

      fs::remove_dir_all(&final_dir).map_err(io(&final_dir))?;
      fs::rename(&staging, &final_dir).map_err(io(&final_dir))?;
    }

    Ok(())
  }

  // The old copy leaves by a rename before the new one arrives by another, so a reader meets the old copy, no copy
  // (a miss) or the new one, never a mix. Should another publisher's copy land in the gap, it stays: it is complete,
  // and it is not the copy that was found corrupt.
  /// Puts the complete upload `staging` at `final_dir` in place of the copy there, which goes to the tier's `tmp/`
  /// and is removed.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the old copy cannot be moved, or the upload cannot be renamed into a place no other copy
  /// took.
  fn swap(&self, staging: &Upload, final_dir: &Path, manifest: &Manifest) -> Result<(), StoreError> {
    let old = Upload(self.root.join("tmp").join(unique_name(&manifest.key)));

    match fs::rename(final_dir, &old) {
      Ok(()) => {}
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
      Err(source) => {
        return Err(StoreError::Io {
          path: final_dir.to_owned(),
          source,
        });
      }
    }

    match fs::rename(staging, final_dir) {
      Ok(()) => Ok(()),
      Err(_) if Manifest::read_tier_copy(final_dir, &manifest.key).is_ok() => Ok(()),
      Err(source) => Err(StoreError::Io {
        path: final_dir.to_owned(),
        source,
      }),
    }
  }
}
