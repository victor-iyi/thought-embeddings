//! Remote tiers: a persistent copy of the store that outlives an ephemeral machine (for example a Colab runtime).
//!
//! A [`Tier`] is anything that can hold whole artifacts; [`DirTier`] is the one this crate ships, backed by a
//! directory (a mounted Drive folder, a share, a second disk). [`Store::with_remote`](crate::Store::with_remote)
//! attaches one: misses are fetched from it and verified, and new artifacts are published to it.

use std::fs;
use std::path::{Path, PathBuf};

use crate::error::{StoreError, io};
use crate::key::Key;
use crate::manifest::{MANIFEST, Manifest, safe_path};
use crate::store::unique_name;

// A tier is never trusted: everything fetched from it is verified against its manifest before the local store accepts
// it, so a torn or concurrent write on the remote side can cost a re-fetch but never a wrong result.
/// A place artifacts can be fetched from and published to.
///
/// Implementations must be shareable across threads; the store calls them from whichever thread asks for an
/// artifact. Nothing a tier returns is trusted: the store verifies every fetched copy before installing it.
///
/// # Examples
///
/// A tier that wraps another and counts what is fetched from it:
///
/// ```
/// use std::path::Path;
/// use std::sync::Arc;
/// use std::sync::atomic::{AtomicUsize, Ordering};
///
/// use the_store::{Determinism, DirTier, Key, Manifest, Producer, Recipe, Store, StoreError, Tier};
///
/// struct Counted {
///   inner: DirTier,
///   fetches: Arc<AtomicUsize>,
/// }
///
/// impl Tier for Counted {
///   fn describe(&self) -> String {
///     format!("counted {}", self.inner.describe())
///   }
///
///   fn has(&self, key: &Key) -> Result<bool, StoreError> {
///     self.inner.has(key)
///   }
///
///   fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
///     self.inner.manifest(key)
///   }
///
///   fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
///     self.fetches.fetch_add(1, Ordering::Relaxed);
///     self.inner.fetch(key, dest)
///   }
///
///   fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
///     self.inner.publish(manifest, dir)
///   }
/// }
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let (drive, laptop, cloud) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
/// let recipe = Recipe::new("demo.counted", Producer::built_in("doc-example", "1"));
///
/// Store::open(laptop.path())?
///   .with_remote(DirTier::open(drive.path())?)
///   .get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x.txt"), "x")?))?;
///
/// let fetches = Arc::new(AtomicUsize::new(0));
/// let counted = Counted { inner: DirTier::open(drive.path())?, fetches: Arc::clone(&fetches) };
/// let store = Store::open(cloud.path())?.with_remote(counted);
///
/// assert!(store.get(&recipe.key())?.is_some(), "fetched from the tier");
/// assert!(store.get(&recipe.key())?.is_some(), "now a local hit");
/// assert_eq!(fetches.load(Ordering::Relaxed), 1);
/// # Ok(())
/// # }
/// ```
pub trait Tier: Send + Sync {
  /// A human-readable description, for status output.
  fn describe(&self) -> String;

  /// Whether the tier holds a complete copy (manifest present) of `key`.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the tier cannot be read.
  fn has(&self, key: &Key) -> Result<bool, StoreError>;

  /// The tier's manifest for `key`, if it holds a complete copy.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] or [`StoreError::Json`] if the manifest cannot be read, and [`StoreError::Corrupt`] if it
  /// does not describe `key`.
  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError>;

  /// Copies the artifact's files and manifest into the empty directory `dest`. Returns `false` if the tier does not
  /// hold the artifact.
  ///
  /// `dest` is an existing, empty staging directory. On an error it may hold a partial copy, which the store
  /// discards.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if a file cannot be copied into `dest`, and the errors of [`Tier::manifest`] if the tier's
  /// manifest is unreadable or does not describe `key`.
  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError>;

  /// Publishes a verified local artifact. Does nothing if the tier already holds a complete copy.
  ///
  /// "Complete" means a manifest that parses and describes this key. The files beside it are not checked here: a
  /// reader verifies them when it fetches.
  ///
  /// # Arguments
  ///
  /// * `manifest` - the artifact's manifest; it names the key and the files to copy.
  /// * `dir` - the artifact's directory in the local store.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] or [`StoreError::Json`] if the upload cannot be written or renamed into place.
  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError>;
}

// Uploads go to a temporary name with the manifest written last, then are renamed into place. On filesystems where
// rename is not atomic (Drive's FUSE mount among them) a reader can still meet a partial copy; it fails verification
// and is fetched again, so correctness never rests on the rename.
/// A tier backed by a directory: a mounted Google Drive folder, a network share or a second disk.
///
/// Laid out like a store: `objects/<2 hex>/<key>/` holds each artifact and `tmp/` the uploads in progress.
///
/// # Examples
///
/// Two machines share one drive: what the first produces, the second fetches instead of producing.
///
/// ```
/// use the_store::{Determinism, DirTier, Outcome, Producer, Recipe, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let (drive, laptop, colab) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
/// let recipe = Recipe::new("demo.shared", Producer::built_in("doc-example", "1"));
///
/// let first = Store::open(laptop.path())?.with_remote(DirTier::open(drive.path())?);
/// first.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("x.txt"), "x")?))?;
///
/// let second = Store::open(colab.path())?.with_remote(DirTier::open(drive.path())?);
/// let (_, outcome) = second.get_or_create(&recipe, Determinism::Exact, |_| Err("must not run".into()))?;
/// assert_eq!(outcome, Outcome::Fetched);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct DirTier {
  /// The tier's root: absolute, and already existing when the tier was opened.
  root: PathBuf,
}

impl DirTier {
  // An unmounted Drive path silently created on local disk would take every upload with the machine, so the root
  // must already exist; only `objects/` and `tmp/` are created beneath it.
  /// Opens a directory tier rooted at an absolute, existing directory (the mounted Drive folder, say).
  ///
  /// The root is never created: a drive that is not mounted is an error, not a new folder on local disk.
  ///
  /// # Errors
  ///
  /// [`StoreError::RelativeRemote`] if `root` is relative, [`StoreError::RemoteMissing`] if it is not an existing
  /// directory, and [`StoreError::Io`] if `objects/` or `tmp/` cannot be created under it.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{DirTier, StoreError, Tier};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let drive = tempfile::tempdir()?;
  /// let tier = DirTier::open(drive.path())?;
  /// assert!(tier.describe().starts_with("dir:"));
  /// assert!(matches!(DirTier::open("relative/drive"), Err(StoreError::RelativeRemote(_))));
  /// assert!(matches!(DirTier::open(drive.path().join("unmounted")), Err(StoreError::RemoteMissing(_))));
  /// # Ok(())
  /// # }
  /// ```
  pub fn open(root: impl Into<PathBuf>) -> Result<Self, StoreError> {
    let root = root.into();

    if root.is_relative() {
      return Err(StoreError::RelativeRemote(root));
    }

    if !root.is_dir() {
      return Err(StoreError::RemoteMissing(root));
    }

    for sub in ["objects", "tmp"] {
      let path = root.join(sub);
      fs::create_dir_all(&path).map_err(io(&path))?;
    }

    Ok(Self { root })
  }

  /// Where the tier keeps `key`: `objects/<shard>/<key>`.
  fn object_dir(&self, key: &Key) -> PathBuf {
    self.root.join("objects").join(key.shard()).join(key.to_hex())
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
      Manifest::read_tier_copy(&dir, key).map(Some)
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
    let manifest = Manifest::read_tier_copy(&dir, key)?;
    copy_tree(&manifest, &dir, dest)?;

    Ok(true)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    let final_dir = self.object_dir(&manifest.key);
    let complete = |dir: &Path| Manifest::read_tier_copy(dir, &manifest.key).is_ok();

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
