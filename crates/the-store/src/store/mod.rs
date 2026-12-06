//! The local store: content-addressed artifacts on disk, verified on read, produced at most once.
//!
//! [`Store`] is the entry point: [`Store::get_or_create`] (and its prehashed and keyed-after variants) for producers,
//! [`Store::get`], [`Store::verify`] and [`Store::verify_feeding`] for readers, and pins, [`Store::verify_many`],
//! [`Store::gc`], [`Store::push`] and [`Store::sweep_staging`] for maintenance, [`Store::push_one`] and
//! [`Store::set_aside`] for sharing with other machines ([`Store::prefetch`], [`Store::push_many`] and
//! [`Store::tier_manifests`] for many keys at once), and [`Store::local`] for machine-local state. An [`Artifact`] is
//! what a read hands back.

mod artifact;
mod aside;
mod batch;
mod feed;
mod gc;
mod list;
mod local;
mod lock;
mod pins;
mod produce;
mod publisher;
mod staging;
mod sweep;
mod transfer;
mod verify;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use artifact::{Artifact, Outcome};
pub use gc::{GcOptions, GcReport};
pub use list::StoreStatus;
pub(crate) use pins::is_pin_name;
pub use pins::{PinsPushed, SHARED_PINS, is_shared_pin};
pub use publisher::{Flushed, Publisher};
pub use staging::write_replacing;
pub(crate) use staging::{unique_name, unique_suffix, write_aside};
pub use transfer::Pushed;
pub use verify::Verification;

use crate::apart::apart;
use crate::cancel::Cancel;
pub(crate) use crate::clock::now_unix_ms;
use crate::durable::sync_staging;
use crate::error::{StoreError, WithCauses, io};
use crate::key::Key;
use crate::manifest::{self, MANIFEST, Manifest};
use crate::sources::SOURCES;
use crate::tier::Tier;

/// The local, content-addressed store.
///
/// Layout under the root: `objects/<shard>/<key>/` (files + `manifest.json`; the shard is the key's first two
/// hexadecimal characters), `tmp/` (staging), `locks/`, `pins/`, `stamps/` (verification stamps), `quarantine/`
/// (artifacts that failed verification, and local copies set aside by [`Store::set_aside`]), `sources/`
/// (local-only fingerprints of source files, see [`Store::fingerprint`]) and, once one is asked for, `local/`
/// (machine-local areas, see [`Store::local`]).
///
/// Cheap to clone (a path, a shared tier and a shared publisher); clones share the directory, the locks, the remote
/// tier and the background publisher, and may be used from several threads and processes at once.
///
/// # Examples
///
/// Produce an artifact, read it back verified, pin it, and collect what no pin reaches:
///
/// ```
/// use std::time::Duration;
///
/// use the_store::{Determinism, GcOptions, Outcome, Producer, Recipe, Store, Verification};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let recipe = Recipe::new("demo.table", Producer::built_in("doc-example", "1"));
///
/// let (made, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
///   std::fs::write(dir.join("table.csv"), "a,b\n1,2\n")?;
///   Ok(())
/// })?;
///
/// assert_eq!(outcome, Outcome::Created);
///
/// // Any later read is checked against the manifest: by stamp while nothing changed, by hash otherwise.
/// let table = store.get(&recipe.key())?.ok_or("published above")?;
/// assert_eq!(std::fs::read_to_string(table.path("table.csv")?)?, "a,b\n1,2\n");
/// assert_eq!(store.verify(&made.key(), false)?, Verification::Stamped);
///
/// // A pin keeps the artifact through garbage collection.
/// store.pin("demo", &made.key())?;
/// let report = store.gc(GcOptions { apply: true, min_age: Duration::ZERO, ..GcOptions::default() })?;
/// assert_eq!((report.kept, report.unreachable.len()), (1, 0));
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Store {
  /// The store's root directory.
  root: PathBuf,
  /// The remote tier, if one was attached.
  remote: Option<Arc<dyn Tier>>,
  /// The background publisher, if one was attached; its queue closes when the last clone holding it drops.
  publisher: Option<Arc<publisher::Uploads>>,
}

impl std::fmt::Debug for Store {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Store")
      .field("root", &self.root)
      .field("remote", &self.remote.as_ref().map(|tier| tier.describe()))
      .field("publisher", &self.publisher.is_some())
      .finish_non_exhaustive()
  }
}

impl Store {
  /// Opens (and creates if needed) a store rooted at `root`.
  ///
  /// The directory and its parents are created if missing, with the store's subdirectories; nothing else is read
  /// or written. Use [`default_root`](crate::default_root) for the root when none is given.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the store's directories cannot be created.
  pub fn open(root: impl Into<PathBuf>) -> Result<Self, StoreError> {
    let root = root.into();

    for sub in ["objects", "tmp", "locks", "pins", "stamps", "quarantine", SOURCES] {
      let path = root.join(sub);
      fs::create_dir_all(&path).map_err(io(&path))?;
    }

    Ok(Self {
      root,
      remote: None,
      publisher: None,
    })
  }

  /// Adds a remote tier: misses are fetched from it, and new artifacts are published to it.
  ///
  /// A new artifact is uploaded before [`Store::get_or_create`] returns, after the key's lock is released, unless
  /// [`Store::with_publisher`] was called. An upload that fails is logged and not returned, since the local copy is
  /// complete; [`Store::push`] uploads it later. With a publisher the upload is queued instead, and a failure
  /// surfaces at [`Store::flush_uploads`]; `the store push` repairs a process that exited before it flushed.
  /// Replaces any tier attached before. [`DirTier`](crate::DirTier) is a tier on a mounted drive, and has an example
  /// of two stores sharing one.
  #[must_use]
  pub fn with_remote(mut self, tier: impl Tier + 'static) -> Self {
    self.remote = Some(Arc::new(tier));
    self
  }

  /// Whether a remote tier is attached ([`Store::with_remote`]).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{DirTier, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let work = tempfile::tempdir()?;
  /// let store = Store::open(work.path().join("local"))?;
  /// assert!(!store.has_remote());
  ///
  /// std::fs::create_dir(work.path().join("remote"))?;
  /// let store = store.with_remote(DirTier::open(work.path().join("remote"))?);
  /// assert!(store.has_remote());
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn has_remote(&self) -> bool {
    self.remote.is_some()
  }

  /// The remote tier attached with [`Store::with_remote`], shared with every clone; `None` without one.
  ///
  /// A caller that also talks to the tier directly (claims, say) takes it from here, so it is the very tier the
  /// store fetches from and publishes to.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::sync::Arc;
  ///
  /// use the_store::{DirTier, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let work = tempfile::tempdir()?;
  /// let store = Store::open(work.path().join("local"))?;
  /// assert!(store.remote().is_none());
  ///
  /// std::fs::create_dir(work.path().join("remote"))?;
  /// let store = store.with_remote(DirTier::open(work.path().join("remote"))?);
  /// let tier = store.remote().ok_or("a tier")?;
  ///
  /// assert!(tier.describe().starts_with("dir:"));
  /// assert!(store.clone().remote().is_some_and(|shared| Arc::ptr_eq(shared, tier)));
  /// assert!(store.without_tier().remote().is_none());
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn remote(&self) -> Option<&Arc<dyn Tier>> {
    self.remote.as_ref()
  }

  /// The store's root directory.
  #[must_use]
  pub fn root(&self) -> &Path {
    &self.root
  }

  // Built in one buffer from one hex encoding: every request for a key starts here.
  /// Where `key` is published: `objects/<shard>/<key>`.
  fn object_dir(&self, key: &Key) -> PathBuf {
    let hex = key.hex();
    let mut dir = PathBuf::with_capacity(self.root.as_os_str().len() + "/objects/".len() + 2 + 1 + hex.len());

    dir.push(&self.root);
    dir.push("objects");
    dir.push(&hex[..2]);
    dir.push(&*hex);

    dir
  }

  /// Where `key`'s verification stamp is kept: `stamps/<key>.json`.
  fn stamp_path(&self, key: &Key) -> PathBuf {
    self.root.join("stamps").join(format!("{key}.json"))
  }

  /// Whether a complete copy of `key` is in the local store (not verified).
  #[must_use]
  pub fn contains(&self, key: &Key) -> bool {
    self.object_dir(key).join(MANIFEST).is_file()
  }

  /// Returns the artifact for `key`, from the local store or else the remote tier, verified.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the store or the remote tier cannot be read or a fetched copy cannot be installed, and
  /// [`StoreError::Json`] if its verification stamp cannot be serialised. A local or fetched copy that fails
  /// verification is quarantined (or dropped) and reported absent, not as an error; the one exception is
  /// [`StoreError::Corrupt`] for a copy that another store sharing this root (without sharing its locks) installed
  /// while this one was fetching, and that then fails verification.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.note", Producer::built_in("doc-example", "1"));
  /// assert!(store.get(&recipe.key())?.is_none(), "nothing made it yet");
  ///
  /// store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("note.txt"), "kept")?))?;
  /// let artifact = store.get(&recipe.key())?.ok_or("published")?;
  /// assert_eq!(std::fs::read_to_string(artifact.path("note.txt")?)?, "kept");
  /// # Ok(())
  /// # }
  /// ```
  pub fn get(&self, key: &Key) -> Result<Option<Artifact>, StoreError> {
    crate::io::assert_off_runtime("Store::get");
    if let Some(artifact) = self.local_copy(key)? {
      return Ok(Some(artifact));
    }

    let Some(remote) = &self.remote else { return Ok(None) };

    if !remote.has(key)? {
      return Ok(None);
    }

    // One fetch per key per machine: a concurrent caller waits here, then finds the copy this one installed. The
    // fetch hashes in parallel while it holds the key's lock, so it runs apart.
    self.apart(|| {
      let _lock = self.lock(key)?;

      Ok(
        self
          .lookup_held(key, &Cancel::new())?
          .found()
          .map(|(artifact, _)| artifact),
      )
    })
  }

  /// [`apart`], its own failure reported against the store's root.
  ///
  /// # Errors
  ///
  /// `work`'s, and [`StoreError::Io`] if it cannot be run apart.
  fn apart<T: Send>(&self, work: impl FnOnce() -> Result<T, StoreError> + Send) -> Result<T, StoreError> {
    apart(work).map_err(|source| StoreError::Io {
      path: self.root.clone(),
      source,
    })?
  }

  // A key derived from what an artifact holds needs its file hashes, not its bytes: reading them here costs one small
  // file, where `get` re-hashes every file of an artifact whose stamp is stale (a copied or cloned store).
  /// The manifest of `key` as published, its files neither verified nor fetched: the local copy's, else the remote
  /// tier's; `None` when neither has it.
  ///
  /// # Errors
  ///
  /// As [`Manifest::read_for`] for a local copy, as [`Tier::manifest`] for the remote tier.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Determinism, NpyWriter, Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let recipe = Recipe::new("demo.array", Producer::built_in("doc-example", "1"));
  /// let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
  ///   Ok(vec![NpyWriter::write_array(dir, "x.npy", &[1], &[7_u8])?])
  /// })?;
  /// let manifest = store.manifest(&artifact.key())?.ok_or("published")?;
  /// assert_eq!(manifest.files, artifact.manifest.files);
  /// # Ok(())
  /// # }
  /// ```
  pub fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    // Read, rather than asked about and then read: a manifest that is not there says so itself.
    match Manifest::read_for(&self.object_dir(key), key) {
      Ok(manifest) => return Ok(Some(manifest)),
      Err(StoreError::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {}
      Err(error) => return Err(error),
    }

    match &self.remote {
      Some(remote) => remote.manifest(key),
      None => Ok(None),
    }
  }

  /// The local copy of `key`, verified; `None` when there is none or it was just quarantined.
  ///
  /// # Errors
  ///
  /// As [`Store::verify`], except that [`StoreError::Corrupt`] becomes `None`.
  fn local_copy(&self, key: &Key) -> Result<Option<Artifact>, StoreError> {
    // The directory is worked out once and handed down: the check, the verification and the artifact all use it.
    let dir = self.object_dir(key);

    match self.verify_inner(key, &dir, false) {
      Ok((manifest, _)) => Ok(Some(Artifact { manifest, dir })),
      // Read, rather than asked about and then read: a missing manifest is a miss. Only the manifest's absence is;
      // a file of the artifact gone missing is still an error.
      Err(StoreError::Io { path, source })
        if source.kind() == std::io::ErrorKind::NotFound && path == dir.join(MANIFEST) =>
      {
        Ok(None)
      }
      // Quarantined: the caller fetches or produces it afresh.
      Err(StoreError::Corrupt { .. }) => Ok(None),
      Err(error) => Err(error),
    }
  }

  // The tier is read once: its manifest's bytes, before any staging is made (a miss makes none), then each file,
  // hashed as it is copied. The bytes are installed as the tier wrote them, and the stamp is their hash, so nothing
  // fetched is read again.
  /// The local copy of `key`, else a verified copy from the remote tier. The caller holds the key's lock, which also
  /// keeps `sweep_staging` away from the fetch's staging.
  ///
  /// A remote copy that cannot be read or fetched is logged and treated as a miss; one that fails verification is
  /// logged and reported as [`Lookup::CorruptOnTier`], so the copy produced next replaces it.
  ///
  /// # Errors
  ///
  /// [`StoreError::Cancelled`] once `cancel` is set during a fetch (nothing is installed); [`StoreError::Io`] if the
  /// store cannot be read, or a fetched copy cannot be written, synced or installed; [`StoreError::Json`] if the
  /// stamp cannot be serialised; and [`StoreError::Corrupt`] if a copy another store installed concurrently fails
  /// verification (it is then quarantined).
  fn lookup_held(&self, key: &Key, cancel: &Cancel) -> Result<Lookup, StoreError> {
    if let Some(artifact) = self.local_copy(key)? {
      return Ok(Lookup::Found(artifact, Outcome::Hit));
    }

    let Some(remote) = &self.remote else {
      return Ok(Lookup::Missing);
    };

    let text = match remote.manifest_bytes(key) {
      Ok(Some(text)) => text,
      Ok(None) => return Ok(Lookup::Missing),
      Err(error) => {
        tracing::warn!(%key, error = %WithCauses(&error), "remote manifest could not be read; treating as a miss");
        return Ok(Lookup::Missing);
      }
    };

    let path = Path::new(MANIFEST);

    let manifest = match manifest::parse_tier_copy(&text, path, key) {
      Ok(manifest) => manifest,
      Err(error) => {
        tracing::warn!(%key, error = %WithCauses(&error), "remote copy could not be fetched; treating as a miss");
        return Ok(Lookup::Missing);
      }
    };

    if let Err(error) = manifest.validate(key) {
      tracing::warn!(%key, error = %WithCauses(&error), "remote copy failed verification; treating as a miss");
      return Ok(Lookup::CorruptOnTier);
    }

    let staging = self.staging_dir(key)?;

    match remote.fetch_hashed(key, &manifest, &staging, cancel) {
      Ok(true) => {}
      Ok(false) => return Ok(Lookup::Missing),
      Err(StoreError::Cancelled) => return Err(StoreError::Cancelled),
      Err(error @ StoreError::Corrupt { .. }) => {
        tracing::warn!(%key, error = %WithCauses(&error), "remote copy failed verification; treating as a miss");
        return Ok(Lookup::CorruptOnTier);
      }
      Err(error) => {
        tracing::warn!(%key, error = %WithCauses(&error), "remote copy could not be fetched; treating as a miss");
        return Ok(Lookup::Missing);
      }
    }

    // The tier's bytes as they are, in place of any manifest a tier's own fetch left.
    let written = staging.join(MANIFEST);
    fs::write(&written, &text).map_err(io(&written))?;

    // An extra file a tier's own fetch left behind: the copy does not match its manifest.
    match Self::check_listing(&manifest, &staging) {
      Ok(_) => {}
      Err(error @ StoreError::Corrupt { .. }) => {
        tracing::warn!(%key, error = %WithCauses(&error), "remote copy failed verification; treating as a miss");
        return Ok(Lookup::CorruptOnTier);
      }
      Err(error) => return Err(error),
    }

    let mut durable: Vec<String> = manifest.files.iter().map(|file| file.path.clone()).collect();
    durable.push(MANIFEST.to_owned());
    sync_staging(&staging, &durable)?;

    let dir = self.object_dir(key);

    if self.install(&staging, key)? {
      // These are the bytes just hashed as they were copied, renamed into place: stamp them rather than hash them.
      self.write_stamp(key, blake3::hash(&text).into(), Self::file_stamps(&dir, &manifest)?)?;

      return Ok(Lookup::Found(Artifact { manifest, dir }, Outcome::Fetched));
    }

    // Another store sharing this root without sharing its locks installed a copy first; this one has not checked it.
    let (manifest, _) = self.verify_inner(key, &dir, false)?;

    Ok(Lookup::Found(Artifact { manifest, dir }, Outcome::Hit))
  }
}

/// What [`Store::lookup_held`] found for a key.
#[expect(
  clippy::large_enum_variant,
  reason = "returned once per lookup and matched at once; a box would cost every hit an allocation"
)]
enum Lookup {
  /// A verified copy, and how it was obtained.
  Found(Artifact, Outcome),
  /// Neither the local store nor the remote tier holds a copy that could be used.
  Missing,
  /// The remote tier's copy was fetched and failed verification: the copy produced next replaces it there.
  CorruptOnTier,
}

impl Lookup {
  /// The copy found, if one was.
  fn found(self) -> Option<(Artifact, Outcome)> {
    match self {
      Self::Found(artifact, outcome) => Some((artifact, outcome)),
      Self::Missing | Self::CorruptOnTier => None,
    }
  }
}
