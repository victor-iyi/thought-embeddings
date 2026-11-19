//! Remote tiers: a persistent copy of the store that outlives an ephemeral machine (for example a Colab runtime).
//!
//! A [`Tier`] is anything that can hold whole artifacts; [`DirTier`] is the one this crate ships, backed by a
//! directory (a mounted Drive folder, a share, a second disk). [`Store::with_remote`](crate::Store::with_remote)
//! attaches one: misses are fetched from it and verified, and new artifacts are published to it.
//!
//! A tier can also hold claims ([`Tier::claim`]): who works on a named job, until when, with a note. They let
//! machines sharing a tier split work, and they are advice, never a lock: nothing published depends on one.

mod claims;
mod upload;

use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{StoreError, io};
use crate::key::Key;
use crate::manifest::{MANIFEST, Manifest};
use upload::copy_tree;

/// Who holds a name on a tier, until when, and a small note for whoever takes over.
///
/// Expiry compares wall clocks across machines, so a lifetime should be long against their drift and a holder
/// should renew well before it ends.
///
/// # Examples
///
/// ```
/// use the_store::{Claim, Claimed, DirTier, Tier};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let drive = tempfile::tempdir()?;
/// let tier = DirTier::open(drive.path())?;
/// let claim = |owner: &str| Claim {
///   owner: owner.into(),
///   host: "laptop".into(),
///   pid: 1,
///   expires_unix_ms: u64::MAX,
///   note: b"epoch 3".to_vec(),
/// };
///
/// assert_eq!(tier.claim("run.a", &claim("first"))?, Claimed::Mine);
/// assert!(matches!(tier.claim("run.a", &claim("second"))?, Claimed::Theirs(held) if held.owner == "first"));
///
/// assert!(tier.request("run.a", b"stop")?);
/// assert_eq!(tier.renew("run.a", &claim("first"))?, Some(b"stop".to_vec()));
///
/// tier.release("run.a", "first")?;
/// assert!(tier.claims()?.is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Claim {
  /// Who holds it: a name unique to one worker, never empty. A [`DirTier`] refuses a claim, a renewal and a release
  /// for an empty owner ([`StoreError::EmptyClaimOwner`]): that is how it reads a claim file not yet written.
  pub owner: String,
  /// The machine it runs on.
  pub host: String,
  /// Its process id there.
  pub pid: u32,
  /// When it lapses unless renewed, milliseconds since the Unix epoch.
  pub expires_unix_ms: u64,
  /// A small note for people, pages and whoever takes over.
  pub note: Vec<u8>,
}

/// What a claim found, from [`Tier::claim`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Claimed {
  /// The name was free, or already held by the same owner: it is the claimer's now.
  Mine,
  /// Another owner holds a live claim on the name.
  Theirs(Claim),
  /// Another owner's claim had expired; it is the claimer's now, and this is the claim it replaced.
  TakenOver {
    /// The expired claim, note included.
    from: Claim,
  },
  /// The tier keeps no claims.
  Unsupported,
}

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

  // Readers verify every fetched copy, so a corrupt one costs a miss, never a wrong result; but `publish` keeps any
  // complete copy, so without this the corrupt one would stay, and every machine would produce the key again.
  /// Publishes a verified local artifact in place of the tier's copy of its key, which a fetch found corrupt.
  ///
  /// Unlike [`Tier::publish`], a complete copy already there is replaced. The default only publishes, which keeps
  /// a complete copy; a tier that can swap one copy for another overrides it, as [`DirTier`] does.
  ///
  /// # Errors
  ///
  /// As [`Tier::publish`].
  fn replace(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.publish(manifest, dir)
  }

  /// Claims `name` for `claim.owner` until `claim.expires_unix_ms`: [`Claimed::Mine`] when it was free or already
  /// the owner's, [`Claimed::Theirs`] while another owner's claim is live, [`Claimed::TakenOver`] when another
  /// owner's claim had expired. A tier that cannot hold claims answers [`Claimed::Unsupported`], as the default
  /// does.
  ///
  /// On a [`DirTier`] a name is a pin name that does not start with a dot. A claim another claimer has created and
  /// not written yet answers [`Claimed::Theirs`] with an empty owner; one that stays unwritten lapses like any other.
  /// No claimer may use the empty owner itself.
  ///
  /// # Errors
  ///
  /// A tier's own: [`DirTier`]'s are [`StoreError::InvalidPinName`] for a name that is not a pin name or starts with
  /// a dot, [`StoreError::EmptyClaimOwner`] for an empty `claim.owner` (nothing is touched), [`StoreError::Json`] and
  /// [`StoreError::Io`].
  fn claim(&self, _name: &str, _claim: &Claim) -> Result<Claimed, StoreError> {
    Ok(Claimed::Unsupported)
  }

  /// Extends a claim and replaces its note; returns a request someone left for the holder, if any.
  ///
  /// The default holds no claims and has no request.
  ///
  /// # Errors
  ///
  /// A tier's own. [`DirTier`]'s are of three kinds, and each asks something else of the caller:
  ///
  /// - [`StoreError::InvalidPinName`] for a name that is not a pin name or starts with a dot, and
  ///   [`StoreError::EmptyClaimOwner`] for an empty `claim.owner`: the caller's own mistake, answered before the tier
  ///   is read or written. The same call fails the same way every time, so it is not one to try again.
  /// - [`StoreError::ClaimLost`] when `claim.owner` no longer holds the claim (it lapsed and was taken over, or it
  ///   was released): the tier answered, and the holder stops what the claim covered.
  /// - [`StoreError::Io`] or [`StoreError::Json`]: the tier could not be read or written, which says nothing about
  ///   who holds the name. A tier whose folder of claims is gone (a drive that dropped away) is such an error, never
  ///   a lost claim: a missing claim counts as released only while the folder that would hold it is there.
  fn renew(&self, _name: &str, _claim: &Claim) -> Result<Option<Vec<u8>>, StoreError> {
    Ok(None)
  }

  /// Gives up `owner`'s claim on `name`; nothing happens when another owner holds it, or no one does.
  ///
  /// # Errors
  ///
  /// A tier's own. [`DirTier`]'s are [`StoreError::InvalidPinName`] for a name that is not a pin name or starts with
  /// a dot and [`StoreError::EmptyClaimOwner`] for an empty `owner`, both the caller's own mistake and answered
  /// before the tier is read or written; and [`StoreError::Io`] for a claim that cannot be read or removed, also
  /// when the tier's folder of claims is gone, which says nothing about who holds the name.
  fn release(&self, _name: &str, _owner: &str) -> Result<(), StoreError> {
    Ok(())
  }

  /// Every claim the tier holds, live or expired, sorted by name; none by default.
  ///
  /// # Errors
  ///
  /// A tier's own, for claims that cannot be listed.
  fn claims(&self) -> Result<Vec<(String, Claim)>, StoreError> {
    Ok(Vec::new())
  }

  /// Leaves a small request for a claim's holder, who receives it at its next [`Tier::renew`]; `false` when no one
  /// holds a claim on `name` (or the tier holds no claims), and nothing is left.
  ///
  /// # Errors
  ///
  /// A tier's own. [`DirTier`]'s are [`StoreError::InvalidPinName`] for a name that is not a pin name or starts with
  /// a dot, the caller's own mistake and answered before the tier is read or written; and [`StoreError::Io`] for a
  /// claim that cannot be read or a request that cannot be written, also when the tier's folder of claims is gone,
  /// which is not "no one holds it".
  fn request(&self, _name: &str, _request: &[u8]) -> Result<bool, StoreError> {
    Ok(false)
  }
}

// Uploads go to a temporary name with the manifest written last, then are renamed into place. On filesystems where
// rename is not atomic (Drive's FUSE mount among them) a reader can still meet a partial copy; it fails verification
// and is fetched again, so correctness never rests on the rename.
/// A tier backed by a directory: a mounted Google Drive folder, a network share or a second disk.
///
/// Laid out like a store: `objects/<2 hex>/<key>/` holds each artifact and `tmp/` the uploads in progress. Beside
/// them `claims/` holds one `<name>.json` per claim and a `<name>.request` left for its holder.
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
  /// Whether exclusive create worked on the mount when the tier was opened: claims are kept only then.
  claims: bool,
}

impl DirTier {
  // An unmounted Drive path silently created on local disk would take every upload with the machine, so the root
  // must already exist; `objects/`, `tmp/` and `claims/` are created beneath it. The test of exclusive create is
  // logged quietly when it fails: every command that names a tier opens it, and only one that asks for a claim has
  // something to tell its user, which it reads from `Claimed::Unsupported`.
  /// Opens a directory tier rooted at an absolute, existing directory (the mounted Drive folder, say).
  ///
  /// The root is never created: a drive that is not mounted is an error, not a new folder on local disk.
  ///
  /// Every open also tests exclusive create on the mount: it makes `claims/` if missing, creates an empty
  /// `claims/.probe-<suffix>`, tries to create it again and removes it. A mount where that does not work (or where
  /// `claims/` cannot be made) keeps no claims: the tier still opens, and [`Tier::claim`] answers
  /// [`Claimed::Unsupported`].
  ///
  /// # Errors
  ///
  /// [`StoreError::RelativeRemote`] if `root` is relative, [`StoreError::RemoteMissing`] if it is not an existing
  /// directory, and [`StoreError::Io`] if `objects/` or `tmp/` cannot be created under it. A failed test of exclusive
  /// create, `claims/` included, is not an error.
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

    let claims = claims::exclusive_create_works(&root.join(claims::CLAIMS));

    if !claims {
      tracing::debug!(root = %root.display(), "exclusive create does not work on this tier; it keeps no claims");
    }

    Ok(Self { root, claims })
  }

  /// Where the tier keeps `key`: `objects/<shard>/<key>`.
  fn object_dir(&self, key: &Key) -> PathBuf {
    self.root.join("objects").join(key.shard()).join(key.to_hex())
  }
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
    self.upload(manifest, dir, false)
  }

  fn replace(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    self.upload(manifest, dir, true)
  }

  fn claim(&self, name: &str, claim: &Claim) -> Result<Claimed, StoreError> {
    self.claim_name(name, claim)
  }

  fn renew(&self, name: &str, claim: &Claim) -> Result<Option<Vec<u8>>, StoreError> {
    self.renew_claim(name, claim)
  }

  fn release(&self, name: &str, owner: &str) -> Result<(), StoreError> {
    self.release_claim(name, owner)
  }

  fn claims(&self) -> Result<Vec<(String, Claim)>, StoreError> {
    self.list_claims()
  }

  fn request(&self, name: &str, request: &[u8]) -> Result<bool, StoreError> {
    self.leave_request(name, request)
  }
}
