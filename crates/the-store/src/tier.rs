//! Remote tiers: a persistent copy of the store that outlives an ephemeral machine (for example a Colab runtime).
//!
//! A [`Tier`] is anything that can hold whole artifacts; [`DirTier`] is the one this crate ships, backed by a
//! directory (a mounted Drive folder, a share, a second disk). [`Store::with_remote`](crate::Store::with_remote)
//! attaches one: misses are fetched from it and verified, and new artifacts are published to it.
//!
//! A tier can also hold claims ([`Tier::claim`]): who works on a named job, until when, with a note. They let
//! machines sharing a tier split work, and they are advice, never a lock: nothing published depends on one. And it
//! can hold pins ([`Tier::pin`]), so a machine that shares it knows what a name such as `dataset.zuco1` means.

mod claims;
mod copy;
mod dir;
mod mount;
mod pins;
mod upload;

use std::collections::BTreeSet;
use std::path::Path;

pub use dir::{DirTier, TIER_MARKER};
use serde::{Deserialize, Serialize};

use crate::cancel::Cancel;
use crate::error::{StoreError, json};
use crate::key::Key;
use crate::manifest::{MANIFEST, Manifest};
use crate::store::Store;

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

  // `Tier::manifest` hands back a parsed manifest, which cannot carry the bytes it was parsed from; the store keeps a
  // fetched copy's manifest as the tier wrote it, so this is the one way those bytes reach it.
  /// The bytes of the tier's manifest for `key`, as the tier holds them; `None` if it holds no complete copy.
  ///
  /// The default asks [`Tier::manifest`] and serialises its answer as the store writes a manifest, which gives the
  /// same bytes for every manifest a store of this build wrote.
  ///
  /// # Errors
  ///
  /// As [`Tier::manifest`], and [`StoreError::Json`] if the default cannot serialise the manifest.
  fn manifest_bytes(&self, key: &Key) -> Result<Option<Vec<u8>>, StoreError> {
    let Some(manifest) = self.manifest(key)? else {
      return Ok(None);
    };

    serde_json::to_vec_pretty(&manifest).map(Some).map_err(json(MANIFEST))
  }

  /// [`Tier::manifest`] of each of `keys`, rows in the order of `keys`.
  ///
  /// The default asks one key after another; a tier whose calls are slow asks them side by side, as [`DirTier`]
  /// does.
  fn manifests(&self, keys: &[Key]) -> Vec<Result<Option<Manifest>, StoreError>> {
    keys.iter().map(|key| self.manifest(key)).collect()
  }

  /// Copies the files `manifest` lists, `key`'s artifact on the tier, into the empty directory `dest`, and checks
  /// each against its entry; `false` if the tier does not hold the artifact.
  ///
  /// `manifest` is the tier's own, already read and validated by the caller; the manifest file itself is not
  /// copied. On an error `dest` may hold a part of the copy, which the store discards. The default copies with
  /// [`Tier::fetch`] and then hashes what landed in `dest`; [`DirTier`] hashes each file as it copies it, so nothing
  /// is read twice.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] naming a file that is missing, extra or not the one its entry describes;
  /// [`StoreError::Cancelled`] once `cancel` is set; and the errors of [`Tier::fetch`].
  fn fetch_hashed(&self, key: &Key, manifest: &Manifest, dest: &Path, cancel: &Cancel) -> Result<bool, StoreError> {
    cancel.check()?;

    if !self.fetch(key, dest)? {
      return Ok(false);
    }

    cancel.check()?;
    Store::check_files(manifest, dest)?;

    Ok(true)
  }

  // Three ways to upload, by what the caller knows of the tier's copy: `publish` reads it first and keeps a complete
  // one; `publish_absent` follows a read that found none, so it reads nothing first and lets the final rename decide
  // (a copy that lands meanwhile is read then, and kept when complete); `replace` swaps a copy that failed
  // verification for the local one.
  /// [`Tier::publish`] for a caller that has just read the tier and found no complete copy of the key.
  ///
  /// The default publishes; a tier that would read its copy first skips that read, as [`DirTier`] does.
  ///
  /// # Errors
  ///
  /// As [`Tier::publish`].
  fn publish_absent(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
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

  /// Marks the tier as one when it is not marked yet: a tier made before its kind kept a marker gets one by the first
  /// push that reaches it. The default keeps no marker.
  ///
  /// # Errors
  ///
  /// A tier's own: [`DirTier`]'s is [`StoreError::Io`] when the marker cannot be written.
  fn mark(&self) -> Result<(), StoreError> {
    Ok(())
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

  /// Keeps pin `name` pointing at `key` on the tier, so another machine that shares it finds what the name means. A
  /// tier that keeps no pins does nothing, as the default does. A store sends only its shared pins
  /// ([`SHARED_PINS`](crate::SHARED_PINS)).
  ///
  /// # Errors
  ///
  /// A tier's own: [`DirTier`]'s are [`StoreError::InvalidPinName`] and [`StoreError::Io`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{DirTier, Producer, Recipe, Tier};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let drive = tempfile::tempdir()?;
  /// let tier = DirTier::open(drive.path())?;
  /// let key = Recipe::new("doc.tier.pin", Producer::built_in("doc", "1")).key();
  ///
  /// tier.pin("dataset.demo", &key)?;
  /// assert_eq!(tier.pinned("dataset.demo")?, Some(key));
  /// assert!(tier.unpin("dataset.demo")?);
  /// assert_eq!(tier.pinned("dataset.demo")?, None);
  /// # Ok(())
  /// # }
  /// ```
  fn pin(&self, _name: &str, _key: &Key) -> Result<(), StoreError> {
    Ok(())
  }

  /// The key the tier's pin `name` holds; `None` when it holds no such pin, or keeps no pins, as the default.
  ///
  /// # Errors
  ///
  /// A tier's own: [`DirTier`]'s are [`StoreError::InvalidPinName`], [`StoreError::Io`] and
  /// [`StoreError::InvalidKey`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{DirTier, Tier};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let drive = tempfile::tempdir()?;
  /// assert_eq!(DirTier::open(drive.path())?.pinned("dataset.demo")?, None);
  /// # Ok(())
  /// # }
  /// ```
  fn pinned(&self, _name: &str) -> Result<Option<Key>, StoreError> {
    Ok(None)
  }

  /// Removes the tier's pin `name`: whether there was one. The default keeps no pins, so there never is.
  ///
  /// # Errors
  ///
  /// A tier's own: [`DirTier`]'s are [`StoreError::InvalidPinName`] and [`StoreError::Io`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{DirTier, Tier};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let drive = tempfile::tempdir()?;
  /// assert!(!DirTier::open(drive.path())?.unpin("dataset.demo")?, "nothing to remove");
  /// # Ok(())
  /// # }
  /// ```
  fn unpin(&self, _name: &str) -> Result<bool, StoreError> {
    Ok(false)
  }

  /// The tier's pins whose names start with `prefix` and are not in `skip`, sorted by name; none by default. Only the
  /// names not skipped are read. A file that is not a pin is left out; one that cannot be read, or holds no key, is
  /// left out with a warning.
  ///
  /// # Errors
  ///
  /// A tier's own, for pins that cannot be listed.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::collections::BTreeSet;
  ///
  /// use the_store::{DirTier, Producer, Recipe, Tier};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let drive = tempfile::tempdir()?;
  /// let tier = DirTier::open(drive.path())?;
  /// let key = Recipe::new("doc.tier.pins", Producer::built_in("doc", "1")).key();
  ///
  /// for name in ["dataset.b", "dataset.a", "dataset.c"] {
  ///   tier.pin(name, &key)?;
  /// }
  ///
  /// let skip = BTreeSet::from(["dataset.c".to_owned()]);
  /// let names: Vec<String> = tier.pins("dataset.", &skip)?.into_iter().map(|(name, _)| name).collect();
  /// assert_eq!(names, ["dataset.a", "dataset.b"]);
  /// # Ok(())
  /// # }
  /// ```
  fn pins(&self, _prefix: &str, _skip: &BTreeSet<String>) -> Result<Vec<(String, Key)>, StoreError> {
    Ok(Vec::new())
  }
}

#[cfg(test)]
pub(crate) mod tests;
