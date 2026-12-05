//! [`DirTier`]: a tier in a directory, its opening, and its answers to the [`Tier`] calls.

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use super::copy::Way;
use super::mount::{MKDIR, READ, STAT, WRITE};
use super::upload::Mode;
use super::{Claim, Claimed, Tier, claims};
use crate::cancel::Cancel;
use crate::error::StoreError;
use crate::io::{HASH, Lane, pool};
use crate::key::Key;
use crate::manifest::{MANIFEST, Manifest, parse_tier_copy};

// Written only by the open that makes `objects/`, so opening a tier that exists costs no call more. A folder that
// holds an `objects/` of its own (a git folder, say) is told apart from a tier by this file.
/// The file at the root of a tier that says the folder is one: made with the tier.
pub const TIER_MARKER: &str = "the-tier";

/// What [`TIER_MARKER`] holds.
const MARKER_TEXT: &[u8] = b"a remote tier of a thought-embeddings store\n";

// Uploads go to a temporary name with the manifest written last, then are renamed into place. On filesystems where
// rename is not atomic (Drive's FUSE mount among them) a reader can still meet a partial copy; it fails verification
// and is fetched again, so correctness never rests on the rename.
/// A tier backed by a directory: a mounted Google Drive folder, a network share or a second disk.
///
/// Laid out like a store: `objects/<2 hex>/<key>/` holds each artifact, `pins/<name>` each shared pin and `tmp/` the
/// uploads in progress. Beside them `claims/` holds one `<name>.json` per claim and a `<name>.request` left for its
/// holder, and [`TIER_MARKER`] says the folder is a tier. Opening the tier makes `objects/` and `claims/`, and the
/// marker with a new `objects/`; `tmp/`, `pins/` and a shard under `objects/` are made by their first write.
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
  pub(super) root: PathBuf,
  /// Whether exclusive create works on the mount, tested at the first claim call; clones share the answer.
  pub(super) claims: Arc<OnceLock<bool>>,
  /// What counts this tier's file calls, when a test attached one.
  #[cfg(any(test, feature = "testing"))]
  pub(super) probe: Option<crate::testing::tier::Probe>,
}

impl DirTier {
  // An unmounted Drive path silently created on local disk would take every upload with the machine, so the root
  // must already exist. On a mount every call is a round trip, so the open makes the two folders others look for
  // and leaves the rest to the call that first needs it.
  /// Opens a directory tier rooted at an absolute, existing directory (the mounted Drive folder, say).
  ///
  /// The root is never created: a drive that is not mounted is an error, not a new folder on local disk. The open
  /// makes `objects/` and `claims/` under it (two calls on the mount), and [`TIER_MARKER`] when it made `objects/`
  /// (one call more, once in the tier's life), and nothing else: `tmp/` waits for the first upload.
  ///
  /// The first claim call tests exclusive create on the mount: it makes `claims/` if missing, creates an empty
  /// `claims/.probe-<suffix>`, tries to create it again and removes it. A mount where that does not work (or where
  /// `claims/` cannot be made) keeps no claims, and [`Tier::claim`] answers [`Claimed::Unsupported`]. Clones share
  /// the answer, so the test runs once.
  ///
  /// # Errors
  ///
  /// [`StoreError::RelativeRemote`] if `root` is relative, [`StoreError::RemoteMissing`] if it is not an existing
  /// directory, and [`StoreError::Io`] if `objects/` cannot be created under it. A `claims/` that cannot be made is
  /// not an error: the first claim call finds that claims are not kept.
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
  /// assert!(drive.path().join("objects").is_dir() && !drive.path().join("tmp").exists());
  /// assert!(drive.path().join(the_store::TIER_MARKER).is_file());
  /// assert!(matches!(DirTier::open("relative/drive"), Err(StoreError::RelativeRemote(_))));
  /// assert!(matches!(DirTier::open(drive.path().join("unmounted")), Err(StoreError::RemoteMissing(_))));
  /// # Ok(())
  /// # }
  /// ```
  pub fn open(root: impl Into<PathBuf>) -> Result<Self, StoreError> {
    Self {
      root: root.into(),
      claims: Arc::default(),
      #[cfg(any(test, feature = "testing"))]
      probe: None,
    }
    .opened()
  }

  /// [`DirTier::open`] with `probe` counting its file calls, the open's own among them.
  ///
  /// # Errors
  ///
  /// As [`DirTier::open`].
  ///
  /// # Examples
  ///
  /// ```
  /// # #[cfg(feature = "testing")]
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_store::DirTier;
  /// use the_store::testing::tier::Probe;
  ///
  /// let drive = tempfile::tempdir()?;
  /// let probe = Probe::default();
  /// DirTier::open_with_probe(drive.path(), probe.clone())?;
  ///
  /// assert_eq!(probe.total(), 3, "`objects/`, its marker and `claims/` made");
  /// # Ok(())
  /// # }
  /// # #[cfg(not(feature = "testing"))]
  /// # fn main() {}
  /// ```
  #[cfg(any(test, feature = "testing"))]
  pub fn open_with_probe(root: impl Into<PathBuf>, probe: crate::testing::tier::Probe) -> Result<Self, StoreError> {
    Self {
      root: root.into(),
      claims: Arc::default(),
      probe: Some(probe),
    }
    .opened()
  }

  /// This tier with `probe` counting its file calls from now on: each look, read, write, directory made, rename,
  /// removal and listing under its root (the claim files' own calls aside).
  #[cfg(any(test, feature = "testing"))]
  #[must_use]
  pub fn with_probe(mut self, probe: crate::testing::tier::Probe) -> Self {
    self.probe = Some(probe);
    self
  }

  // The root is not looked at first: making `objects/` in it answers whether it is a directory, and only a failure
  // pays a second look, to tell a missing root from one that cannot be written.
  /// The body of [`DirTier::open`], on a tier whose root and probe are set: two calls on the mount, three on a new
  /// tier.
  ///
  /// # Errors
  ///
  /// As [`DirTier::open`].
  fn opened(self) -> Result<Self, StoreError> {
    if self.root.is_relative() {
      return Err(StoreError::RelativeRemote(self.root));
    }

    let objects = self.root.join("objects");

    match self.mount(MKDIR, || fs::create_dir(&objects)) {
      Ok(()) => self.write_marker()?,
      Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
      Err(_) if !self.mount(STAT, || self.root.is_dir()) => return Err(StoreError::RemoteMissing(self.root)),
      Err(source) => return Err(StoreError::Io { path: objects, source }),
    }

    // Made here, where a claimer looks for it; one that cannot be made is the claim test's to find.
    let claims = self.root.join(claims::CLAIMS);
    let _ = self.mount(MKDIR, || fs::create_dir(&claims));

    Ok(self)
  }

  /// Writes [`TIER_MARKER`] at the root: one call on the mount.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] when it cannot be written.
  fn write_marker(&self) -> Result<(), StoreError> {
    let marker = self.root.join(TIER_MARKER);

    self
      .mount(WRITE, || fs::write(&marker, MARKER_TEXT))
      .map_err(|source| StoreError::Io { path: marker, source })
  }

  // The test is logged quietly when it fails: only a caller that asks for a claim has something to tell its user,
  // which it reads from `Claimed::Unsupported`.
  /// Whether this tier keeps claims: exclusive create works on its mount, tested by the first call that asks.
  pub(super) fn keeps_claims(&self) -> bool {
    *self.claims.get_or_init(|| {
      let works = claims::exclusive_create_works(&self.root.join(claims::CLAIMS));

      if !works {
        tracing::debug!(root = %self.root.display(), "exclusive create does not work on this tier; it keeps no claims");
      }

      works
    })
  }

  /// Where the tier keeps `key`: `objects/<shard>/<key>`.
  pub(super) fn object_dir(&self, key: &Key) -> PathBuf {
    self.root.join("objects").join(key.shard()).join(key.to_hex())
  }

  // Read, rather than asked about and then read: a manifest that is not there says so itself. A mount that answers
  // something other than "not found" for a missing file (a FUSE mount's `EIO`, say) is asked once more, by a look.
  /// The bytes of `manifest.json` in the tier's directory `dir`; `None` when there is none.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the manifest is there and cannot be read.
  fn read_manifest(&self, dir: &Path) -> Result<Option<Vec<u8>>, StoreError> {
    let path = dir.join(MANIFEST);

    match self.mount(READ, || fs::read(&path)) {
      Ok(bytes) => Ok(Some(bytes)),
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
      Err(source) => {
        if self.mount(STAT, || path.is_file()) {
          Err(StoreError::Io { path, source })
        } else {
          Ok(None)
        }
      }
    }
  }

  /// The tier's own check of the manifest under `dir`, read whole in one call: it describes `key`.
  ///
  /// # Errors
  ///
  /// As [`Manifest::read_tier_copy`].
  pub(super) fn tier_copy(&self, dir: &Path, key: &Key) -> Result<Manifest, StoreError> {
    self.mount(READ, || Manifest::read_tier_copy(dir, key))
  }
}

impl Tier for DirTier {
  fn describe(&self) -> String {
    format!("dir:{}", self.root.display())
  }

  // A look, and a write only on a tier made before markers: one write per tier, ever.
  fn mark(&self) -> Result<(), StoreError> {
    if self.mount(STAT, || self.root.join(TIER_MARKER).is_file()) {
      return Ok(());
    }

    self.write_marker()
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    crate::io::assert_off_runtime("DirTier::has");
    let path = self.object_dir(key).join(MANIFEST);

    Ok(self.mount(STAT, || path.is_file()))
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    crate::io::assert_off_runtime("DirTier::manifest");
    let dir = self.object_dir(key);

    let Some(text) = self.read_manifest(&dir)? else {
      return Ok(None);
    };

    parse_tier_copy(&text, &dir.join(MANIFEST), key).map(Some)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    crate::io::assert_off_runtime("DirTier::fetch");
    let dir = self.object_dir(key);

    let Some(text) = self.read_manifest(&dir)? else {
      return Ok(false);
    };

    // The remote is untrusted: a manifest that does not describe `key`, or names paths outside the artifact, is
    // rejected before anything is copied.
    let manifest = parse_tier_copy(&text, &dir.join(MANIFEST), key)?;
    self.copy_tree(&manifest, &dir, dest, Way::Down)?;

    Ok(true)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    crate::io::assert_off_runtime("DirTier::publish");
    self.upload(manifest, dir, Mode::Publish)
  }

  fn replace(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    crate::io::assert_off_runtime("DirTier::replace");
    self.upload(manifest, dir, Mode::Replace)
  }

  fn manifest_bytes(&self, key: &Key) -> Result<Option<Vec<u8>>, StoreError> {
    self.read_manifest(&self.object_dir(key))
  }

  fn manifests(&self, keys: &[Key]) -> Vec<Result<Option<Manifest>, StoreError>> {
    pool(Lane::Leaf).install(|| keys.par_iter().with_max_len(1).map(|key| self.manifest(key)).collect())
  }

  fn fetch_hashed(&self, key: &Key, manifest: &Manifest, dest: &Path, cancel: &Cancel) -> Result<bool, StoreError> {
    self.fetch_hashed_on(key, manifest, dest, cancel, pool(Lane::Leaf), &HASH)
  }

  fn publish_absent(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.upload(manifest, dir, Mode::Absent)
  }

  fn claim(&self, name: &str, claim: &Claim) -> Result<Claimed, StoreError> {
    crate::io::assert_off_runtime("DirTier::claim");
    self.claim_name(name, claim)
  }

  fn renew(&self, name: &str, claim: &Claim) -> Result<Option<Vec<u8>>, StoreError> {
    crate::io::assert_off_runtime("DirTier::renew");
    self.renew_claim(name, claim)
  }

  fn release(&self, name: &str, owner: &str) -> Result<(), StoreError> {
    crate::io::assert_off_runtime("DirTier::release");
    self.release_claim(name, owner)
  }

  fn claims(&self) -> Result<Vec<(String, Claim)>, StoreError> {
    crate::io::assert_off_runtime("DirTier::claims");
    self.list_claims()
  }

  fn request(&self, name: &str, request: &[u8]) -> Result<bool, StoreError> {
    crate::io::assert_off_runtime("DirTier::request");
    self.leave_request(name, request)
  }

  fn pin(&self, name: &str, key: &Key) -> Result<(), StoreError> {
    crate::io::assert_off_runtime("DirTier::pin");
    self.pin_name(name, key)
  }

  fn pinned(&self, name: &str) -> Result<Option<Key>, StoreError> {
    crate::io::assert_off_runtime("DirTier::pinned");
    self.pinned_name(name)
  }

  fn unpin(&self, name: &str) -> Result<bool, StoreError> {
    crate::io::assert_off_runtime("DirTier::unpin");
    self.unpin_name(name)
  }

  fn pins(&self, prefix: &str, skip: &BTreeSet<String>) -> Result<Vec<(String, Key)>, StoreError> {
    crate::io::assert_off_runtime("DirTier::pins");
    self.list_pins(prefix, skip)
  }
}
