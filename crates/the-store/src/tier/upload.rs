//! Uploads to a directory tier: an artifact copied into the tier's `tmp/` and renamed into place, or swapped over a
//! copy a reader found corrupt, with nothing left behind in `tmp/` when a step fails.

use std::fs;
use std::path::{Path, PathBuf};

use super::DirTier;
use super::copy::Way;
use super::mount::{MKDIR, REMOVE, RENAME};
use crate::error::{StoreError, io};
use crate::manifest::Manifest;
use crate::store::unique_name;

/// What an upload does about the copy the tier may already hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
  /// [`Tier::publish`](super::Tier::publish): read the tier's copy first, and keep a complete one.
  Publish,
  /// [`Tier::publish_absent`](super::Tier::publish_absent): the caller just found no complete copy, so nothing is
  /// read first; a copy that lands meanwhile is read when the final rename finds it, and kept when complete.
  Absent,
  /// [`Tier::replace`](super::Tier::replace): put the upload in place of the tier's copy.
  Replace,
}

/// A directory under the tier's `tmp/` that removes itself when dropped, unless it was renamed away or never made.
struct Upload<'a> {
  /// The tier it is on, whose mount the removal goes through.
  tier: &'a DirTier,
  /// The directory: an upload in progress, or a replaced copy on its way out.
  dir: PathBuf,
  /// Whether it is there to remove.
  armed: bool,
}

impl<'a> Upload<'a> {
  /// A name under `tmp/` for an upload of `manifest`'s key, not made yet.
  fn named(tier: &'a DirTier, manifest: &Manifest) -> Self {
    Self {
      tier,
      dir: tier.root.join("tmp").join(unique_name(&manifest.key)),
      armed: false,
    }
  }
}

impl Drop for Upload<'_> {
  fn drop(&mut self) {
    if self.armed {
      let _ = self.tier.mount(REMOVE, || fs::remove_dir_all(&self.dir));
    }
  }
}

impl DirTier {
  /// [`Tier::publish`](super::Tier::publish), [`Tier::publish_absent`](super::Tier::publish_absent) or
  /// [`Tier::replace`](super::Tier::replace), as `mode` says: copies the artifact in `dir` into the tier's `tmp/`
  /// and renames it into place.
  ///
  /// The staging under `tmp/` is made by its first write, `tmp/` included, and so is the key's shard under
  /// `objects/`.
  ///
  /// # Errors
  ///
  /// As [`Tier::publish`](super::Tier::publish). The upload's directory under `tmp/` is removed on every error.
  pub(super) fn upload(&self, manifest: &Manifest, dir: &Path, mode: Mode) -> Result<(), StoreError> {
    let final_dir = self.object_dir(&manifest.key);
    let complete = |dir: &Path| self.tier_copy(dir, &manifest.key).is_ok();

    if mode == Mode::Publish && complete(&final_dir) {
      return Ok(());
    }

    let mut staging = Upload::named(self, manifest);
    self
      .mount(MKDIR, || fs::create_dir_all(&staging.dir))
      .map_err(io(&staging.dir))?;
    staging.armed = true;

    self.copy_tree(manifest, dir, &staging.dir, Way::Up)?;

    if let Some(parent) = final_dir.parent() {
      self.mount(MKDIR, || fs::create_dir_all(parent)).map_err(io(parent))?;
    }

    if mode == Mode::Replace {
      return self.swap(&mut staging, &final_dir, manifest);
    }

    if self.mount(RENAME, || fs::rename(&staging.dir, &final_dir)).is_ok() {
      staging.armed = false;

      return Ok(());
    }

    // Another publisher got there first, or something else is in the way: a partial copy (no manifest) or a manifest
    // that does not describe this key. Replace either; a complete, matching copy stays (readers verify).
    if complete(&final_dir) {
      return Ok(());
    }

    self
      .mount(REMOVE, || fs::remove_dir_all(&final_dir))
      .map_err(io(&final_dir))?;
    self
      .mount(RENAME, || fs::rename(&staging.dir, &final_dir))
      .map_err(io(&final_dir))?;
    staging.armed = false;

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
  fn swap(&self, staging: &mut Upload<'_>, final_dir: &Path, manifest: &Manifest) -> Result<(), StoreError> {
    let mut old = Upload::named(self, manifest);

    match self.mount(RENAME, || fs::rename(final_dir, &old.dir)) {
      Ok(()) => old.armed = true,
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
      Err(source) => {
        return Err(StoreError::Io {
          path: final_dir.to_owned(),
          source,
        });
      }
    }

    match self.mount(RENAME, || fs::rename(&staging.dir, final_dir)) {
      Ok(()) => {
        staging.armed = false;

        Ok(())
      }
      Err(_) if self.tier_copy(final_dir, &manifest.key).is_ok() => Ok(()),
      Err(source) => Err(StoreError::Io {
        path: final_dir.to_owned(),
        source,
      }),
    }
  }
}
