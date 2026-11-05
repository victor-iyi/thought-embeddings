//! Remote tiers: a persistent copy of the store that outlives an ephemeral machine (for example a Colab runtime).

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{StoreError, io};
use crate::key::Key;
use crate::manifest::{MANIFEST, Manifest, safe_path};
use crate::store::unique_name;

/// A place artifacts can be fetched from and published to.
///
/// A tier is never trusted: everything fetched from it is verified against its manifest before the local store
/// accepts it, so a torn or concurrent write on the remote side can cost a re-fetch but never a wrong result.
pub trait Tier: Send + Sync {
  /// A human-readable description, for status output.
  fn describe(&self) -> String;

  /// Whether the tier holds a complete copy (manifest present) of `key`.
  fn has(&self, key: &Key) -> Result<bool, StoreError>;

  /// The tier's manifest for `key`, if it holds a complete copy.
  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError>;

  /// Copies the artifact's files and manifest into the empty directory `dest`. Returns `false` if the tier does not
  /// hold the artifact.
  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError>;

  /// Publishes a verified local artifact. Does nothing if the tier already holds a complete copy.
  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError>;
}

/// A tier backed by a directory: a mounted Google Drive folder, a network share or a second disk.
///
/// Uploads go to a temporary name with the manifest written last, then are renamed into place. On filesystems where
/// rename is not atomic (Drive's FUSE mount among them) a reader can still meet a partial copy; it fails
/// verification and is fetched again, so correctness never rests on the rename.
#[derive(Debug, Clone)]
pub struct DirTier {
  root: PathBuf,
}

impl DirTier {
  /// Opens (and creates if needed) a directory tier.
  pub fn open(root: impl Into<PathBuf>) -> Result<Self, StoreError> {
    let root = root.into();
    for sub in ["objects", "tmp"] {
      let path = root.join(sub);
      fs::create_dir_all(&path).map_err(io(&path))?;
    }
    Ok(Self { root })
  }

  fn object_dir(&self, key: &Key) -> PathBuf {
    self.root.join("objects").join(key.shard()).join(key.to_hex())
  }
}

fn copy_tree(manifest: &Manifest, from: &Path, to: &Path) -> Result<(), StoreError> {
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

impl Tier for DirTier {
  fn describe(&self) -> String {
    format!("dir:{}", self.root.display())
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    Ok(self.object_dir(key).join(MANIFEST).is_file())
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    let dir = self.object_dir(key);
    if dir.join(MANIFEST).is_file() {
      Manifest::read_for(&dir, key).map(Some)
    } else {
      Ok(None)
    }
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    let dir = self.object_dir(key);
    if !dir.join(MANIFEST).is_file() {
      return Ok(false);
    }
    // The remote is untrusted: a manifest that does not describe `key`, or names paths outside the artifact, is
    // rejected before anything is copied.
    let manifest = Manifest::read_for(&dir, key)?;
    copy_tree(&manifest, &dir, dest)?;
    Ok(true)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    let final_dir = self.object_dir(&manifest.key);
    let complete = |dir: &Path| Manifest::read_for(dir, &manifest.key).is_ok();
    if complete(&final_dir) {
      return Ok(());
    }
    let staging = self.root.join("tmp").join(unique_name(&manifest.key));
    fs::create_dir_all(&staging).map_err(io(&staging))?;
    copy_tree(manifest, dir, &staging)?;
    if let Some(parent) = final_dir.parent() {
      fs::create_dir_all(parent).map_err(io(parent))?;
    }
    if fs::rename(&staging, &final_dir).is_err() {
      // Another publisher got there first, or something else is in the way: a partial copy (no manifest) or a manifest
      // that does not describe this key. Replace either; a complete, matching copy stays (readers verify).
      if complete(&final_dir) {
        fs::remove_dir_all(&staging).map_err(io(&staging))?;
      } else {
        fs::remove_dir_all(&final_dir).map_err(io(&final_dir))?;
        fs::rename(&staging, &final_dir).map_err(io(&final_dir))?;
      }
    }
    Ok(())
  }
}
