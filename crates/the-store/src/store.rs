//! The local store: content-addressed artifacts on disk, verified on read, produced at most once.
//!
//! [`Store`] is the entry point: [`Store::get_or_create`] (and its prehashed and keyed-after variants) for producers,
//! [`Store::get`] and [`Store::verify`] for readers, and pins, [`Store::gc`], [`Store::push`] and
//! [`Store::sweep_staging`] for maintenance. An [`Artifact`] is what a read hands back.
//!
//! ```
//! use the_store::{Determinism, GcOptions, Outcome, Producer, Recipe, Store, Verification};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//! let recipe = Recipe::new("demo.table", Producer::built_in("doc-example", "1"));
//! let (made, outcome) = store.get_or_create(&recipe, Determinism::Exact, |dir| {
//!   std::fs::write(dir.join("table.csv"), "a,b\n1,2\n")?;
//!   Ok(())
//! })?;
//! assert_eq!(outcome, Outcome::Created);
//! assert_eq!(store.verify(&made.key(), false)?, Verification::Stamped, "unchanged since it was hashed");
//!
//! store.pin("demo", &made.key())?;
//! let report = store.gc(GcOptions { apply: true, min_age: std::time::Duration::ZERO, ..GcOptions::default() })?;
//! assert_eq!((report.kept, report.unreachable.len()), (1, 0));
//! # Ok(())
//! # }
//! ```

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::apart::apart;
use crate::error::{BoxError, StoreError, io, json};
use crate::key::{Key, Recipe};
use crate::manifest::{self, Determinism, FORMAT, FileEntry, MANIFEST, Manifest, safe_path};
use crate::npy::Npy;
use crate::sources::{Identity, SOURCES};
use crate::tier::Tier;

/// How an artifact was obtained. Serialised in `snake_case` (`"hit"`, `"fetched"`, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
  /// It was already in the local store.
  Hit,
  /// It was copied from the remote tier and verified.
  Fetched,
  /// It was produced now.
  Created,
  /// It was produced now, but another producer published first; the other copy is kept.
  Raced,
}

/// How a read was verified. Serialised in `snake_case`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verification {
  /// Every file was hashed and matched its manifest.
  Hashed,
  /// Every file's size, modification and change times and inode matched the stamp written the last time it was
  /// hashed, so it was not hashed again.
  Stamped,
}

/// A published, verified artifact: its manifest and where its files are.
///
/// The files never change while the store holds them, so paths and maps taken from an artifact stay valid; a later
/// quarantine or garbage collection renames or unlinks, which leaves open files and maps intact.
#[derive(Clone, Debug)]
pub struct Artifact {
  /// Its manifest.
  pub manifest: Manifest,
  /// Its directory in the local store.
  pub dir: PathBuf,
}

impl Artifact {
  /// The artifact's key: its recipe's [`Recipe::key`].
  #[must_use]
  pub fn key(&self) -> Key {
    self.manifest.key
  }

  /// Absolute path of one of the artifact's files. Fails for a path that is absolute or leaves the artifact.
  ///
  /// The path is not checked against the manifest: a name the artifact does not hold gives a path that does not
  /// exist.
  ///
  /// # Arguments
  ///
  /// * `relative` - the file's path inside the artifact, as [`FileEntry::path`] lists it.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] if `relative` may not name an artifact file.
  pub fn path(&self, relative: &str) -> Result<PathBuf, StoreError> {
    Ok(self.dir.join(safe_path(relative)?))
  }

  /// Maps one of the artifact's NPY files; the store never rewrites a published file, so the map stays valid.
  ///
  /// # Arguments
  ///
  /// * `relative` - the NPY file's path inside the artifact.
  ///
  /// # Errors
  ///
  /// As [`Artifact::path`] and [`Npy::open`].
  pub fn npy(&self, relative: &str) -> Result<Npy, StoreError> {
    Npy::open(self.path(relative)?)
  }
}

/// Counts for `the store status`, from [`Store::status`].
#[derive(Clone, Debug, Serialize)]
pub struct StoreStatus {
  /// The store's root directory.
  pub root: PathBuf,
  /// Number of published artifacts whose manifest reads.
  pub artifacts: usize,
  /// Published artifacts whose manifest does not parse; `the store verify` quarantines them.
  pub unreadable: usize,
  /// Total bytes of their files.
  pub bytes: u64,
  /// Number of pins.
  pub pins: usize,
  /// Staging directories left behind by interrupted producers.
  pub stale_staging: usize,
  /// Quarantined (corrupt) artifacts.
  pub quarantined: usize,
  /// The remote tier, if any.
  pub remote: Option<String>,
}

/// Options for garbage collection, for [`Store::gc`].
///
/// The default only reports, removes staging older than a day, and spares artifacts younger than an hour.
#[derive(Clone, Copy, Debug)]
pub struct GcOptions {
  /// Delete for real; otherwise only report.
  pub apply: bool,
  /// Staging directories (and quarantined artifacts) older than this are removed, unless their producer still holds
  /// the key's lock.
  pub staging_older_than: Duration,
  /// Artifacts younger than this are never collected, so a result produced moments ago is safe before it is pinned.
  pub min_age: Duration,
}

impl Default for GcOptions {
  fn default() -> Self {
    Self {
      apply: false,
      staging_older_than: Duration::from_hours(24),
      min_age: Duration::from_hours(1),
    }
  }
}

/// What garbage collection found (and removed, when applied), from [`Store::gc`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct GcReport {
  /// Artifacts reachable from a pin.
  pub kept: usize,
  /// Artifacts not reachable from any pin.
  pub unreachable: Vec<Key>,
  /// Bytes those artifacts hold.
  pub unreachable_bytes: u64,
  /// Stale staging directories.
  pub stale_staging: usize,
  /// Unreachable artifacts kept because they are younger than `min_age` or their key is locked.
  pub spared: usize,
  /// Old quarantined artifacts.
  pub old_quarantine: usize,
  /// Whether anything was deleted.
  pub applied: bool,
}

/// What a stamp records about one file: size, modification time, and (on Unix) change time and inode. The change
/// time cannot be set by user code, so a same-size rewrite with the modification time restored still shows.
#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct FileStamp {
  /// The file's path inside the artifact.
  path: String,
  /// Size in bytes.
  bytes: u64,
  /// Modification time, nanoseconds since the Unix epoch.
  mtime_ns: u128,
  /// Change time, nanoseconds since the Unix epoch (Unix; 0 elsewhere).
  ctime_ns: i128,
  /// Inode number (Unix; 0 elsewhere).
  inode: u64,
}

/// The record `stamps/<key>.json` holds: what an artifact looked like the last time every file was hashed.
#[derive(Debug, Serialize, Deserialize)]
struct Stamp {
  /// BLAKE3 of the manifest's bytes, so a rewritten manifest voids the stamp.
  manifest: Key,
  /// One stamp per file, in manifest order.
  files: Vec<FileStamp>,
}

/// Counts names made in this process, so two made in the same nanosecond still differ.
static COUNTER: AtomicU64 = AtomicU64::new(0);

/// `<pid>-<nanoseconds>-<count>`: a suffix no other name made by this or any other process shares.
fn unique_suffix() -> String {
  let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
  let count = COUNTER.fetch_add(1, Ordering::Relaxed);

  format!("{}-{nanos}-{count}", std::process::id())
}

/// A name no other staging directory, in this or any other process, will use. It starts with the full key, so a sweep
/// can take that key's lock before removing it.
///
/// # Arguments
///
/// * `key` - the artifact the directory (or quarantined copy, or tier upload) belongs to.
pub(crate) fn unique_name(key: &Key) -> String {
  format!("{key}-{}", unique_suffix())
}

/// A producer's failure as the store reports it: its own cancellation stays `Cancelled`.
///
/// # Arguments
///
/// * `key` - the artifact being produced (or the provisional key of a keyed-after producer).
/// * `source` - the error the producer returned.
fn producer_error(key: Key, source: BoxError) -> StoreError {
  match source.downcast::<StoreError>() {
    Ok(error) if matches!(*error, StoreError::Cancelled) => StoreError::Cancelled,
    Ok(error) => StoreError::Producer { key, source: error },
    Err(source) => StoreError::Producer { key, source },
  }
}

/// Milliseconds since the Unix epoch now; 0 if the clock is before it, saturating far in the future.
fn now_unix_ms() -> u64 {
  let millis = SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0, |d| d.as_millis());

  u64::try_from(millis).unwrap_or(u64::MAX)
}

/// The key a staging or quarantine entry is named after: the first 64 characters of its name, when they are one.
///
/// # Arguments
///
/// * `name` - the entry's file name, as made by [`unique_name`] (or anything else found there).
fn entry_key(name: &str) -> Option<Key> {
  name.get(..64).and_then(|hex| hex.parse().ok())
}

/// Whether `path` was last modified at least `age` ago; `false` when that cannot be read or lies in the future.
///
/// # Arguments
///
/// * `path` - the entry to judge; a symbolic link is judged by itself, not its target.
/// * `age` - the minimum age.
fn is_older(path: &Path, age: Duration) -> bool {
  fs::symlink_metadata(path)
    .and_then(|meta| meta.modified())
    .ok()
    .and_then(|time| time.elapsed().ok())
    .is_some_and(|elapsed| elapsed >= age)
}

/// The stamp of one artifact file as it is now.
///
/// # Arguments
///
/// * `relative` - the file's path inside the artifact, recorded in the stamp.
/// * `path` - the file on disk.
///
/// # Errors
///
/// [`StoreError::Io`] if its metadata cannot be read.
fn file_stamp(relative: &str, path: &Path) -> Result<FileStamp, StoreError> {
  let identity = Identity::of(&fs::metadata(path).map_err(io(path))?);

  Ok(FileStamp {
    path: relative.to_owned(),
    bytes: identity.bytes,
    mtime_ns: identity.mtime_ns,
    ctime_ns: identity.ctime_ns,
    inode: identity.inode,
  })
}

/// Merges the entries a producer hashed while writing with hashes of every other file in staging.
///
/// # Arguments
///
/// * `key` - the artifact being produced, for errors.
/// * `staging` - the staging directory the producer wrote.
/// * `supplied` - the entries the producer returned; each must name a file in staging, once, with its size.
///
/// # Returns
///
/// Every file's entry, sorted by path.
///
/// # Errors
///
/// [`StoreError::Prehashed`] for a supplied entry that is repeated, names no file or has the wrong size;
/// [`StoreError::InvalidPath`] or [`StoreError::ReservedPath`] for a file in staging the store may not publish; and
/// [`StoreError::Io`] if staging cannot be listed or a file hashed.
fn collect_files(key: Key, staging: &Path, supplied: Vec<FileEntry>) -> Result<Vec<FileEntry>, StoreError> {
  let wrong = |path: &str, reason| StoreError::Prehashed {
    key,
    path: path.to_owned(),
    reason,
  };

  let mut known = std::collections::BTreeMap::new();

  for entry in supplied {
    let path = entry.path.clone();

    if known.insert(path.clone(), entry).is_some() {
      return Err(wrong(&path, "supplied twice"));
    }
  }

  let listed = manifest::list_staging_files(staging)?;

  for path in &listed {
    safe_path(path)?;
  }

  let mut files = Vec::with_capacity(listed.len());
  let mut unhashed = Vec::new();

  for path in listed {
    match known.remove(&path) {
      Some(entry) => {
        // A stat, not a hash: the producer hashed these bytes as it wrote them.
        let on_disk = staging.join(safe_path(&path)?);
        let bytes = fs::metadata(&on_disk).map_err(io(&on_disk))?.len();

        if bytes != entry.bytes {
          return Err(wrong(&path, "its size differs from the file in staging"));
        }

        files.push(entry);
      }
      None => unhashed.push(path),
    }
  }

  if let Some(path) = known.keys().next() {
    return Err(wrong(path, "no such file in staging"));
  }

  files.extend(manifest::hash_files(staging, &unhashed)?);
  files.sort_by(|a, b| a.path.cmp(&b.path));

  Ok(files)
}

/// A staging directory that removes itself unless it was renamed into place.
struct Staging(
  /// The directory under `tmp/`.
  PathBuf,
);

impl Drop for Staging {
  fn drop(&mut self) {
    if self.0.exists() {
      let _ = fs::remove_dir_all(&self.0);
    }
  }
}

impl std::ops::Deref for Staging {
  type Target = Path;
  fn deref(&self) -> &Path {
    &self.0
  }
}

/// The local, content-addressed store.
///
/// Layout under the root: `objects/<2 hex>/<key>/` (files + `manifest.json`), `tmp/` (staging), `locks/`, `pins/`,
/// `stamps/` (verification stamps), `quarantine/` (artifacts that failed verification) and `sources/` (local-only
/// fingerprints of source files, see [`Store::fingerprint`]).
///
/// Cheap to clone (a path and a shared tier); clones share the directory, the locks and the remote tier, and may be
/// used from several threads and processes at once.
#[derive(Clone)]
pub struct Store {
  /// The store's root directory.
  root: PathBuf,
  /// The remote tier, if one was attached.
  remote: Option<Arc<dyn Tier>>,
}

impl std::fmt::Debug for Store {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Store")
      .field("root", &self.root)
      .field("remote", &self.remote.as_ref().map(|tier| tier.describe()))
      .finish_non_exhaustive()
  }
}

/// Holds the operating system's lock (exclusive, or shared for a provisional key) on a per-key lock file. The lock is released when this is dropped, and
/// by the operating system if the process dies, so a crashed producer never leaves a key locked. The lock file itself
/// is never deleted: deleting it would let two processes lock two different files of the same name.
struct KeyLock {
  /// The open, locked lock file; closing it releases the lock.
  _file: fs::File,
}

impl Store {
  /// Opens (and creates if needed) a store rooted at `root`.
  ///
  /// Creates the store's subdirectories; nothing else is read or written. Use [`default_root`](crate::default_root)
  /// for the root when none is given.
  ///
  /// # Arguments
  ///
  /// * `root` - the store's directory; it and its parents are created if missing.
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

    Ok(Self { root, remote: None })
  }

  /// Adds a remote tier: misses are fetched from it, and new artifacts are published to it.
  ///
  /// Replaces any tier attached before.
  ///
  /// # Arguments
  ///
  /// * `tier` - the remote, for example a [`DirTier`](crate::DirTier) on a mounted drive.
  #[must_use]
  pub fn with_remote(mut self, tier: impl Tier + 'static) -> Self {
    self.remote = Some(Arc::new(tier));
    self
  }

  /// The store's root directory.
  #[must_use]
  pub fn root(&self) -> &Path {
    &self.root
  }

  /// Where `key` is published: `objects/<shard>/<key>`.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact.
  fn object_dir(&self, key: &Key) -> PathBuf {
    self.root.join("objects").join(key.shard()).join(key.to_hex())
  }

  /// Where `key`'s verification stamp is kept: `stamps/<key>.json`.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact.
  fn stamp_path(&self, key: &Key) -> PathBuf {
    self.root.join("stamps").join(format!("{key}.json"))
  }

  /// Whether a complete copy of `key` is in the local store (not verified).
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact asked about.
  #[must_use]
  pub fn contains(&self, key: &Key) -> bool {
    self.object_dir(key).join(MANIFEST).is_file()
  }

  /// Returns the artifact for `key`, from the local store or else the remote tier, verified.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact asked for.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the store or the remote tier cannot be read or a fetched copy cannot be installed, and
  /// [`StoreError::Json`] if its verification stamp cannot be serialised. A local or fetched copy that fails
  /// verification is quarantined (or dropped) and reported absent, not as an error; the one exception is
  /// [`StoreError::Corrupt`] for a copy that another store sharing this root (without sharing its locks) installed
  /// while this one was fetching, and that then fails verification.
  pub fn get(&self, key: &Key) -> Result<Option<Artifact>, StoreError> {
    if let Some(artifact) = self.local(key)? {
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

      Ok(self.lookup_held(key)?.map(|(artifact, _)| artifact))
    })
  }

  /// [`apart`], its own failure reported against the store's root.
  ///
  /// # Arguments
  ///
  /// * `work` - what to run apart.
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
  /// # Arguments
  ///
  /// * `key` - the artifact asked about.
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
    if self.contains(key) {
      return Manifest::read_for(&self.object_dir(key), key).map(Some);
    }

    match &self.remote {
      Some(remote) => remote.manifest(key),
      None => Ok(None),
    }
  }

  /// The local copy of `key`, verified; `None` when there is none or it was just quarantined.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact asked for.
  ///
  /// # Errors
  ///
  /// As [`Store::verify`], except that [`StoreError::Corrupt`] becomes `None`.
  fn local(&self, key: &Key) -> Result<Option<Artifact>, StoreError> {
    if !self.contains(key) {
      return Ok(None);
    }

    match self.verify_inner(key, false) {
      Ok((manifest, _)) => Ok(Some(Artifact {
        manifest,
        dir: self.object_dir(key),
      })),
      // Quarantined: the caller fetches or produces it afresh.
      Err(StoreError::Corrupt { .. }) => Ok(None),
      Err(error) => Err(error),
    }
  }

  /// The local copy of `key`, else a verified copy from the remote tier. The caller holds the key's lock, which also
  /// keeps `sweep_staging` away from the fetch's staging.
  ///
  /// A remote copy that cannot be fetched or fails verification is logged and treated as a miss.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact asked for; the caller holds its lock.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the store or the remote tier cannot be read, or a fetched copy cannot be synced or
  /// installed; [`StoreError::Json`] if the stamp cannot be serialised; and [`StoreError::Corrupt`] if a copy another
  /// store installed concurrently fails verification (it is then quarantined).
  fn lookup_held(&self, key: &Key) -> Result<Option<(Artifact, Outcome)>, StoreError> {
    if let Some(artifact) = self.local(key)? {
      return Ok(Some((artifact, Outcome::Hit)));
    }

    let Some(remote) = &self.remote else { return Ok(None) };

    if !remote.has(key)? {
      return Ok(None);
    }

    let staging = self.staging_dir(key)?;

    match remote.fetch(key, &staging) {
      Ok(true) => {}
      Ok(false) => return Ok(None),
      Err(error) => {
        tracing::warn!(%key, %error, "remote copy could not be fetched; treating as a miss");
        return Ok(None);
      }
    }

    let checked = Manifest::read_hashed_for(&staging, key)
      .and_then(|(manifest, hash)| Self::check_files(&manifest, &staging).map(|()| (manifest, hash)));

    let (manifest, manifest_hash) = match checked {
      Ok(checked) => checked,
      Err(error) => {
        tracing::warn!(%key, %error, "remote copy failed verification; treating as a miss");
        return Ok(None);
      }
    };

    let mut durable = manifest::list_files(&staging)?;
    durable.push(MANIFEST.to_owned());
    manifest::sync_staging(&staging, &durable)?;

    let dir = self.object_dir(key);

    if self.install(&staging, key)? {
      // These are the bytes just hashed in staging, renamed into place: stamp them rather than hash them again.
      self.write_stamp(key, manifest_hash, self.file_stamps(&manifest)?)?;

      return Ok(Some((Artifact { manifest, dir }, Outcome::Fetched)));
    }

    // Another store sharing this root without sharing its locks installed a copy first; this one has not checked it.
    let (manifest, _) = self.verify_inner(key, false)?;

    Ok(Some((Artifact { manifest, dir }, Outcome::Hit)))
  }

  // `produce` writes into an empty staging directory; nothing is visible to readers until the files are hashed, the
  // manifest is written last and the directory is renamed into place. Only one producer per key runs at a time on a
  // machine; a second caller waits for the key's lock and then reuses the result. A producer that fails with
  // `StoreError::Cancelled` makes this return `Cancelled`, with its staging removed.
  /// Returns the artifact for `recipe`, running `produce` only if neither the local store nor the remote tier has it.
  ///
  /// # Arguments
  ///
  /// * `recipe` - what to get; its key names the artifact.
  /// * `determinism` - whether `produce` gives the same bytes every run; recorded in the manifest, and with
  ///   [`Determinism::Exact`] a disagreement with the remote tier's copy is an error.
  /// * `produce` - writes the artifact's files into the empty directory it is given; may create subdirectories, and
  ///   may not write `manifest.json` or a name the OS file browser uses.
  ///
  /// # Returns
  ///
  /// The verified artifact and how it was obtained.
  ///
  /// # Errors
  ///
  /// - [`StoreError::Producer`] if `produce` fails, or [`StoreError::Cancelled`] if it was cancelled; nothing is
  ///   published either way.
  /// - [`StoreError::InvalidPath`], [`StoreError::ReservedPath`] or [`StoreError::SpecialFile`] if staging holds
  ///   something the store may not publish; nothing is published.
  /// - [`StoreError::Nondeterministic`] if a deterministic producer's output differs from the remote tier's copy, or
  ///   from a copy another store sharing this root (without sharing its locks) installed first.
  /// - [`StoreError::Corrupt`] if such a concurrently installed copy fails verification (it is quarantined), or a
  ///   fetched copy installed by such a store does.
  /// - [`StoreError::Io`] or [`StoreError::Json`] if the store cannot be read or written.
  pub fn get_or_create<F>(
    &self,
    recipe: &Recipe,
    determinism: Determinism,
    produce: F,
  ) -> Result<(Artifact, Outcome), StoreError>
  where
    F: FnOnce(&Path) -> Result<(), BoxError> + Send,
  {
    self.get_or_create_prehashed(recipe, determinism, |dir| produce(dir).map(|()| Vec::new()))
  }

  // Supplied files are checked by size only (their writer hashed the bytes it wrote; `verify --force` re-reads them);
  // every other file in staging is hashed as usual. An entry for a missing file, a repeated entry or a size mismatch
  // fails with `StoreError::Prehashed` and publishes nothing.
  /// [`Store::get_or_create`] for a producer that hashed some files as it wrote them and returns their entries.
  ///
  /// # Arguments
  ///
  /// * `recipe` - what to get.
  /// * `determinism` - as for [`Store::get_or_create`].
  /// * `produce` - writes the files and returns the entries of those it hashed (from [`NpyWriter`](crate::NpyWriter)
  ///   or [`BlobWriter`](crate::BlobWriter)); files without an entry are hashed by the store.
  ///
  /// # Errors
  ///
  /// As [`Store::get_or_create`], plus [`StoreError::Prehashed`] if a returned entry names a missing file, repeats
  /// one or has the wrong size.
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
  ///   let entry = NpyWriter::write_array(dir, "x.npy", &[3], &[1_u32, 2, 3])?;
  ///   std::fs::write(dir.join("notes.txt"), "hashed by the store")?;
  ///   Ok(vec![entry])
  /// })?;
  /// assert_eq!(artifact.npy("x.npy")?.as_slice::<u32>()?, [1, 2, 3]);
  /// assert_eq!(artifact.manifest.files.len(), 2);
  /// # Ok(())
  /// # }
  /// ```
  pub fn get_or_create_prehashed<F>(
    &self,
    recipe: &Recipe,
    determinism: Determinism,
    produce: F,
  ) -> Result<(Artifact, Outcome), StoreError>
  where
    F: FnOnce(&Path) -> Result<Vec<FileEntry>, BoxError> + Send,
  {
    let key = recipe.key();

    if let Some(artifact) = self.local(&key)? {
      return Ok((artifact, Outcome::Hit));
    }

    // Everything under the key's lock (the producer, the hashing and syncing of the commit) runs apart.
    self.apart(|| {
      // Blocks while another producer (or fetcher) of this key runs; it then finds that one's stamped result.
      let lock = self.lock(&key)?;

      if let Some(found) = self.lookup_held(&key)? {
        return Ok(found);
      }

      let staging = self.staging_dir(&key)?;
      let started = Instant::now();
      let supplied = produce(&staging).map_err(|source| producer_error(key, source))?;

      self.commit(recipe, determinism, &staging, supplied, started, lock)
    })
  }

  // The producer runs before its key is known (a source hashed in the same pass that parses it), so it cannot hold the
  // key's lock while it runs. It holds a shared lock on the provisional key instead, from before its staging exists
  // until that staging is installed or removed: `sweep_staging` and `gc` (which need the lock exclusively) then leave
  // the staging alone, while producers with the same hint still run side by side. The key's lock is taken once the
  // recipe is known (provisional, then real: a provisional key never names a recipe, so no cycle can form), and an
  // artifact another caller published meanwhile wins (this run's copy is dropped, reported as `Raced`).
  /// [`Store::get_or_create_prehashed`] for a producer that learns its recipe only by producing: it returns the recipe
  /// with the entries of the files it hashed as it wrote them.
  ///
  /// `hint` names the staging directory and the producer in errors (no recipe exists yet to name them).
  ///
  /// # Arguments
  ///
  /// * `hint` - a stable description of the work (a source path, say); its hash is the provisional key.
  /// * `determinism` - as for [`Store::get_or_create`].
  /// * `produce` - writes the files and returns the recipe it learned and the entries of the files it hashed.
  ///
  /// # Errors
  ///
  /// As [`Store::get_or_create_prehashed`].
  pub fn create_keyed_after<F>(
    &self,
    hint: &str,
    determinism: Determinism,
    produce: F,
  ) -> Result<(Artifact, Outcome), StoreError>
  where
    F: FnOnce(&Path) -> Result<(Recipe, Vec<FileEntry>), BoxError> + Send,
  {
    let provisional = Key::from(blake3::hash(hint.as_bytes()));

    // The producer and the commit run under locks, so apart.
    self.apart(|| {
      // Declared before the staging, so it is released only after the staging is installed or removed.
      let _guard = self.lock_shared(&provisional)?;
      let staging = self.staging_dir(&provisional)?;
      let started = Instant::now();
      let (recipe, supplied) = produce(&staging).map_err(|source| producer_error(provisional, source))?;

      let key = recipe.key();
      let lock = self.lock(&key)?;

      if let Some((artifact, _)) = self.lookup_held(&key)? {
        return Ok((artifact, Outcome::Raced));
      }

      self.commit(&recipe, determinism, &staging, supplied, started, lock)
    })
  }

  /// Writes the manifest of a produced staging directory, installs it under the recipe's key and stamps it.
  ///
  /// Releases `lock` once the local copy is in place, then publishes to the remote tier.
  ///
  /// # Arguments
  ///
  /// * `recipe` - the recipe the staging directory was produced for.
  /// * `determinism` - recorded in the manifest; [`Determinism::Exact`] checks the remote tier's copy first.
  /// * `staging` - the produced staging directory.
  /// * `supplied` - the producer's prehashed entries.
  /// * `started` - when the producer started, for [`Manifest::wall_ms`].
  /// * `lock` - the key's lock, held by the caller.
  ///
  /// # Errors
  ///
  /// [`StoreError::Prehashed`], [`StoreError::InvalidPath`], [`StoreError::ReservedPath`] or
  /// [`StoreError::SpecialFile`] for staging that cannot be published; [`StoreError::Nondeterministic`] for an exact
  /// producer that disagrees with the remote copy or with a copy another store installed first;
  /// [`StoreError::Corrupt`] if that other copy fails verification; [`StoreError::Io`] or [`StoreError::Json`].
  /// Nothing of this run is installed when any is returned.
  fn commit(
    &self,
    recipe: &Recipe,
    determinism: Determinism,
    staging: &Staging,
    supplied: Vec<FileEntry>,
    started: Instant,
    lock: KeyLock,
  ) -> Result<(Artifact, Outcome), StoreError> {
    let key = recipe.key();
    let wall_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let files = collect_files(key, staging, supplied)?;

    let manifest = Manifest {
      format: FORMAT,
      key,
      recipe: recipe.clone(),
      determinism,
      output: manifest::output_hash(&files),
      files,
      wall_ms,
      created_unix_ms: now_unix_ms(),
    };

    let manifest_hash = manifest.write_hashed(staging)?;

    // A deterministic producer that disagrees with the remote copy is reported before anything is installed, so the
    // disagreement is never served as a later hit.
    if determinism == Determinism::Exact
      && let Some(remote) = &self.remote
      // A remote manifest that does not describe this key is not a copy of it.
      && let Ok(Some(theirs)) = remote.manifest(&key)
      && theirs.output != manifest.output
    {
      return Err(StoreError::Nondeterministic {
        key,
        local: manifest.output,
        remote: theirs.output,
      });
    }

    // Durable before the rename makes them visible, so a stamp (written after it) never vouches for lost blocks.
    let mut durable: Vec<String> = manifest.files.iter().map(|file| file.path.clone()).collect();
    durable.push(MANIFEST.to_owned());
    manifest::sync_staging(staging, &durable)?;

    let dir = self.object_dir(&key);

    let (artifact, outcome) = if self.install(staging, &key)? {
      self.write_stamp(&key, manifest_hash, self.file_stamps(&manifest)?)?;
      (Artifact { manifest, dir }, Outcome::Created)
    } else {
      // Another store sharing this root without sharing its locks published first; check its copy and keep it.
      let (theirs, _) = self.verify_inner(&key, false)?;

      if determinism == Determinism::Exact && theirs.output != manifest.output {
        return Err(StoreError::Nondeterministic {
          key,
          local: manifest.output,
          remote: theirs.output,
        });
      }

      (Artifact { manifest: theirs, dir }, Outcome::Raced)
    };

    // The local copy is complete and stamped: waiters need not wait for the upload.
    drop(lock);
    self.publish_remote(&artifact);

    Ok((artifact, outcome))
  }

  /// Publishes `artifact` to the remote tier, if there is one; a failure is logged, never returned.
  ///
  /// # Arguments
  ///
  /// * `artifact` - a complete, installed local artifact.
  fn publish_remote(&self, artifact: &Artifact) {
    let Some(remote) = &self.remote else { return };

    if let Err(error) = remote.publish(&artifact.manifest, &artifact.dir) {
      // The local copy is complete and verified; a failed upload is retried by `the store push`.
      tracing::warn!(key = %artifact.manifest.key, %error, "publishing to the remote tier failed");
    }
  }

  /// A new, empty staging directory for `key` under `tmp/`, removed when dropped unless installed.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact (or provisional key) it is for; it starts the directory's name.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the directory cannot be created.
  fn staging_dir(&self, key: &Key) -> Result<Staging, StoreError> {
    let path = self.root.join("tmp").join(unique_name(key));
    fs::create_dir_all(&path).map_err(io(&path))?;

    Ok(Staging(path))
  }

  /// Renames a complete staging directory into place. Returns `false` when another copy was already there, in which
  /// case the staging copy is discarded and the existing one kept.
  ///
  /// A directory without a manifest in the way is moved to quarantine and the rename tried once more.
  ///
  /// # Arguments
  ///
  /// * `staging` - the complete, synced staging directory.
  /// * `key` - the artifact it holds.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the rename fails for another reason, or the parent directory cannot be created or synced.
  fn install(&self, staging: &Path, key: &Key) -> Result<bool, StoreError> {
    let target = self.object_dir(key);

    if let Some(parent) = target.parent() {
      fs::create_dir_all(parent).map_err(io(parent))?;
    }

    for attempt in 0..2 {
      match fs::rename(staging, &target) {
        Ok(()) => {
          if let Some(parent) = target.parent() {
            manifest::sync_dir(parent)?;
          }

          return Ok(true);
        }
        Err(_) if target.join(MANIFEST).is_file() => {
          fs::remove_dir_all(staging).map_err(io(staging))?;
          return Ok(false);
        }
        // A directory with no manifest (an interrupted removal, say) would block this key for good: move it aside
        // and try once more.
        Err(_) if attempt == 0 && target.is_dir() => {
          let aside = self.root.join("quarantine").join(unique_name(key));
          fs::rename(&target, &aside).map_err(io(&target))?;
          tracing::warn!(%key, moved = %aside.display(), "moved an incomplete artifact directory aside");
        }
        Err(source) => return Err(StoreError::Io { path: target, source }),
      }
    }

    unreachable!("the second attempt returns")
  }

  /// The lock file of `key`: `locks/<key>.lock`.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact.
  fn lock_path(&self, key: &Key) -> PathBuf {
    self.root.join("locks").join(format!("{key}.lock"))
  }

  /// Opens (creating if needed, never truncating) the lock file of `key`, unlocked.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened.
  fn open_lock(&self, key: &Key) -> Result<(fs::File, PathBuf), StoreError> {
    let path = self.lock_path(key);

    let file = fs::OpenOptions::new()
      .write(true)
      .create(true)
      .truncate(false)
      .open(&path)
      .map_err(io(&path))?;

    Ok((file, path))
  }

  /// Tries the per-key lock once. `None` means another producer (in this or another process) holds it.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locking fails for a reason other than contention.
  fn try_lock(&self, key: &Key) -> Result<Option<KeyLock>, StoreError> {
    let (file, path) = self.open_lock(key)?;

    match file.try_lock() {
      Ok(()) => Ok(Some(KeyLock { _file: file })),
      Err(fs::TryLockError::WouldBlock) => Ok(None),
      Err(fs::TryLockError::Error(source)) => Err(StoreError::Io { path, source }),
    }
  }

  /// Takes the per-key lock shared, blocking only while someone holds it exclusively (a sweep removing that key's
  /// staging, for the moment it takes).
  ///
  /// Used for a provisional key: any number of producers may share it, and an exclusive [`Store::try_lock`] (which
  /// `sweep_staging` and `gc` take before removing an entry) fails while one does.
  ///
  /// # Arguments
  ///
  /// * `key` - the provisional key whose staging the caller is about to create.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locked.
  fn lock_shared(&self, key: &Key) -> Result<KeyLock, StoreError> {
    let (file, path) = self.open_lock(key)?;
    file.lock_shared().map_err(io(&path))?;

    Ok(KeyLock { _file: file })
  }

  /// Takes the per-key lock, blocking (not polling) while another producer holds it.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the lock file cannot be opened or locked.
  fn lock(&self, key: &Key) -> Result<KeyLock, StoreError> {
    let (file, path) = self.open_lock(key)?;

    match file.try_lock() {
      Ok(()) => return Ok(KeyLock { _file: file }),
      Err(fs::TryLockError::WouldBlock) => {}
      Err(fs::TryLockError::Error(source)) => return Err(StoreError::Io { path, source }),
    }

    tracing::info!(%key, "waiting for another producer of this key");

    let started = Instant::now();
    file.lock().map_err(io(&path))?;
    tracing::debug!(%key, waited_ms = started.elapsed().as_millis(), "took the key's lock");

    Ok(KeyLock { _file: file })
  }

  /// Hashes every file under `dir` and checks the listing, each file and the output hash against `manifest`.
  ///
  /// # Arguments
  ///
  /// * `manifest` - the manifest to check against (already validated for its key).
  /// * `dir` - the artifact (or fetched staging) directory.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] naming an extra, missing or mismatched file (or the manifest, for a wrong output hash),
  /// and [`StoreError::Io`] if a file cannot be listed or hashed.
  fn check_files(manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    let present = manifest::list_files(dir)?;
    let expected: Vec<&str> = manifest.files.iter().map(|file| file.path.as_str()).collect();

    if present.iter().map(String::as_str).ne(expected.iter().copied()) {
      let path = present
        .into_iter()
        .find(|p| !expected.contains(&p.as_str()))
        .unwrap_or_else(|| "(missing file)".into());

      return Err(StoreError::Corrupt {
        key: manifest.key,
        path,
      });
    }

    let hashed = manifest::hash_files(dir, &present)?;

    for (got, want) in hashed.iter().zip(&manifest.files) {
      if got != want {
        return Err(StoreError::Corrupt {
          key: manifest.key,
          path: want.path.clone(),
        });
      }
    }

    if manifest::output_hash(&manifest.files) != manifest.output {
      return Err(StoreError::Corrupt {
        key: manifest.key,
        path: MANIFEST.to_owned(),
      });
    }

    Ok(())
  }

  /// What a stamp records about each of the artifact's files right now.
  ///
  /// # Arguments
  ///
  /// * `manifest` - the artifact's manifest; its files are looked up in the artifact's published directory.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if a file's metadata cannot be read.
  fn file_stamps(&self, manifest: &Manifest) -> Result<Vec<FileStamp>, StoreError> {
    let dir = self.object_dir(&manifest.key);

    manifest
      .files
      .iter()
      .map(|file| file_stamp(&file.path, &dir.join(safe_path(&file.path)?)))
      .collect()
  }

  /// Records that `key` verified with this manifest and these file stamps.
  ///
  /// Not synced: a stamp lost to a crash only costs a re-hash.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact.
  /// * `manifest` - BLAKE3 of its manifest's bytes.
  /// * `files` - its files' stamps, in manifest order.
  ///
  /// # Errors
  ///
  /// [`StoreError::Json`] if the stamp cannot be serialised, and [`StoreError::Io`] if it cannot be written.
  fn write_stamp(&self, key: &Key, manifest: Key, files: Vec<FileStamp>) -> Result<(), StoreError> {
    let path = self.stamp_path(key);
    let text = serde_json::to_vec(&Stamp { manifest, files }).map_err(json(&path))?;

    fs::write(&path, text).map_err(io(&path))
  }

  // Only evidence of corruption quarantines: a file that does not match, an extra or missing file, or a manifest that
  // does not parse or does not describe `key`. An I/O error (too many open files, say) is returned as it is and the
  // artifact stays. Unless `force` is set, files whose stamp matches their last full verification are not re-hashed.
  /// Verifies a local artifact against its manifest; a failure quarantines it and returns [`StoreError::Corrupt`].
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact to verify.
  /// * `force` - hash every file even when its stamp matches; also re-reads files a producer hashed as it wrote them.
  ///
  /// # Returns
  ///
  /// Whether the files were hashed or trusted by their stamps.
  ///
  /// # Errors
  ///
  /// [`StoreError::Corrupt`] if a file, the file list or the manifest does not match (the artifact is then
  /// quarantined), and [`StoreError::Io`] if the artifact is not held or a file cannot be read.
  pub fn verify(&self, key: &Key, force: bool) -> Result<Verification, StoreError> {
    Ok(self.verify_inner(key, force)?.1)
  }

  /// [`Store::verify`], also returning the manifest it read (once).
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact to verify.
  /// * `force` - hash every file even when its stamp matches.
  ///
  /// # Errors
  ///
  /// As [`Store::verify`].
  fn verify_inner(&self, key: &Key, force: bool) -> Result<(Manifest, Verification), StoreError> {
    let dir = self.object_dir(key);

    let (manifest, manifest_hash) = match Manifest::read_hashed_for(&dir, key) {
      Ok(read) => read,
      Err(error @ (StoreError::Json { .. } | StoreError::Corrupt { .. } | StoreError::InvalidPath(_))) => {
        tracing::warn!(%key, %error, "unreadable manifest");
        self.quarantine(key)?;

        return Err(StoreError::Corrupt {
          key: *key,
          path: MANIFEST.to_owned(),
        });
      }
      Err(error) => return Err(error),
    };

    // Taken before hashing, so a file that changes while it is hashed no longer matches the stamp written below.
    let current = self.file_stamps(&manifest).ok();

    if !force
      && let Some(current) = &current
      && let Ok(text) = fs::read(self.stamp_path(key))
      && let Ok(stamp) = serde_json::from_slice::<Stamp>(&text)
      && stamp.manifest == manifest_hash
      && stamp.files == *current
      // A stamped read still lists the directory, so an added file is noticed.
      && manifest::list_files(&dir)?.iter().map(String::as_str).eq(manifest.files.iter().map(|f| f.path.as_str()))
    {
      return Ok((manifest, Verification::Stamped));
    }

    match Self::check_files(&manifest, &dir) {
      Ok(()) => {}
      Err(error @ StoreError::Corrupt { .. }) => {
        self.quarantine(key)?;
        return Err(error);
      }
      Err(error) => return Err(error),
    }

    let files = match current {
      Some(files) => files,
      None => self.file_stamps(&manifest)?,
    };

    self.write_stamp(key, manifest_hash, files)?;

    Ok((manifest, Verification::Hashed))
  }

  /// Moves `key`'s directory to `quarantine/` and drops its stamp; already gone counts as done.
  ///
  /// # Arguments
  ///
  /// * `key` - the artifact that failed verification.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the rename fails for a reason other than the directory being gone.
  fn quarantine(&self, key: &Key) -> Result<(), StoreError> {
    let from = self.object_dir(key);
    let to = self.root.join("quarantine").join(unique_name(key));

    match fs::rename(&from, &to) {
      Ok(()) => {}
      // Another reader quarantined it first.
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
      Err(source) => return Err(StoreError::Io { path: from, source }),
    }

    let _ = fs::remove_file(self.stamp_path(key));
    tracing::warn!(%key, quarantined = %to.display(), "artifact failed verification");

    Ok(())
  }

  /// The key of every published artifact (every object directory holding a manifest), without reading a manifest.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the objects directory cannot be listed.
  pub fn keys(&self) -> Result<Vec<Key>, StoreError> {
    let objects = self.root.join("objects");
    let mut out = Vec::new();

    for shard in fs::read_dir(&objects).map_err(io(&objects))? {
      let shard = shard.map_err(io(&objects))?.path();

      if !shard.is_dir() {
        continue;
      }

      for entry in fs::read_dir(&shard).map_err(io(&shard))? {
        let entry = entry.map_err(io(&shard))?;
        let dir = entry.path();

        if !dir.join(MANIFEST).is_file() {
          continue;
        }

        if let Ok(key) = entry.file_name().to_string_lossy().parse() {
          out.push(key);
        } else {
          tracing::warn!(path = %dir.display(), "skipping an object directory not named after a key");
        }
      }
    }

    out.sort();

    Ok(out)
  }

  // A manifest torn by a crash is the likeliest corruption; it is reported, not fatal, so the rest stay visible.
  /// Every readable manifest, oldest first, and the keys whose manifest does not parse or does not describe its key.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the objects directory cannot be listed.
  pub fn scan(&self) -> Result<(Vec<Manifest>, Vec<Key>), StoreError> {
    let mut manifests = Vec::new();
    let mut unreadable = Vec::new();

    for key in self.keys()? {
      match Manifest::read_for(&self.object_dir(&key), &key) {
        Ok(manifest) => manifests.push(manifest),
        Err(error @ (StoreError::Json { .. } | StoreError::Corrupt { .. } | StoreError::InvalidPath(_))) => {
          tracing::warn!(%key, %error, "unreadable manifest; `the store verify` quarantines it");
          unreadable.push(key);
        }
        Err(error) => return Err(error),
      }
    }

    manifests.sort_by_key(|manifest| manifest.created_unix_ms);

    Ok((manifests, unreadable))
  }

  /// Every published artifact's manifest, oldest first; fails if any manifest is unreadable (see [`Store::scan`]).
  ///
  /// # Errors
  ///
  /// As [`Store::scan`], plus [`StoreError::Corrupt`] for the first unreadable manifest.
  pub fn list(&self) -> Result<Vec<Manifest>, StoreError> {
    let (manifests, unreadable) = self.scan()?;

    if let Some(key) = unreadable.first() {
      return Err(StoreError::Corrupt {
        key: *key,
        path: MANIFEST.to_owned(),
      });
    }

    Ok(manifests)
  }

  /// Accepts a non-empty pin name of ASCII letters, digits, `-`, `_` and `.`.
  ///
  /// # Arguments
  ///
  /// * `name` - the candidate pin name.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] for anything else.
  fn check_pin_name(name: &str) -> Result<(), StoreError> {
    let ok = !name.is_empty()
      && name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));

    if ok {
      Ok(())
    } else {
      Err(StoreError::InvalidPinName(name.to_owned()))
    }
  }

  // Written beside the store's staging and renamed into place, so a crash leaves the old pin or the new one, never an
  // empty file that garbage collection would have to guess about.
  /// Pins an artifact so garbage collection keeps it and everything it was computed from.
  ///
  /// Pinning an existing name moves it to `key`. The key is not checked against the store: a pin may name an
  /// artifact that is still to be fetched.
  ///
  /// # Arguments
  ///
  /// * `name` - the pin's name: letters, digits, `-`, `_` and `.`.
  /// * `key` - the artifact to keep.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] if `name` is refused, and [`StoreError::Io`] if the pin cannot be written.
  pub fn pin(&self, name: &str, key: &Key) -> Result<(), StoreError> {
    Self::check_pin_name(name)?;

    let pins = self.root.join("pins");
    let temp = self.root.join("tmp").join(format!("pin-{name}-{}", unique_suffix()));

    let written = fs::File::create(&temp).and_then(|mut file| {
      std::io::Write::write_all(&mut file, key.to_hex().as_bytes())?;
      file.sync_all()
    });

    if let Err(source) = written {
      let _ = fs::remove_file(&temp);
      return Err(StoreError::Io { path: temp, source });
    }

    let path = pins.join(name);

    if let Err(source) = fs::rename(&temp, &path) {
      let _ = fs::remove_file(&temp);
      return Err(StoreError::Io { path, source });
    }

    manifest::sync_dir(&pins)
  }

  /// Removes a pin.
  ///
  /// # Arguments
  ///
  /// * `name` - the pin to remove.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] if `name` is refused, [`StoreError::PinNotFound`] if no such pin exists, and
  /// [`StoreError::Io`] if it cannot be removed.
  pub fn unpin(&self, name: &str) -> Result<(), StoreError> {
    Self::check_pin_name(name)?;

    let path = self.root.join("pins").join(name);

    if !path.is_file() {
      return Err(StoreError::PinNotFound(name.to_owned()));
    }

    fs::remove_file(&path).map_err(io(&path))
  }

  /// The key pin `name` holds, or `None` if there is no such pin; reads that one pin only.
  ///
  /// # Arguments
  ///
  /// * `name` - the pin's name.
  ///
  /// # Errors
  ///
  /// [`StoreError::InvalidPinName`] if `name` is refused, [`StoreError::Io`] if the pin cannot be read, and
  /// [`StoreError::InvalidKey`] if it holds no key.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Producer, Recipe, Store};
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let key = Recipe::new("doc.pin", Producer::built_in("doc", "1")).key();
  /// assert_eq!(store.pinned("latest")?, None);
  /// store.pin("latest", &key)?;
  /// assert_eq!(store.pinned("latest")?, Some(key));
  /// # Ok(())
  /// # }
  /// ```
  pub fn pinned(&self, name: &str) -> Result<Option<Key>, StoreError> {
    Self::check_pin_name(name)?;

    let path = self.root.join("pins").join(name);

    let text = match fs::read_to_string(&path) {
      Ok(text) => text,
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
      Err(source) => return Err(StoreError::Io { path, source }),
    };

    text.trim().parse().map(Some)
  }

  /// All pins, sorted by name; an entry that is not a pin, or a pin that holds no key, is skipped with a warning.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the pins directory cannot be read.
  pub fn pins(&self) -> Result<Vec<(String, Key)>, StoreError> {
    self.read_pins(false)
  }

  // Garbage collection reads pins strictly: a pin it skipped would turn everything only it protects into garbage.
  /// All pins, sorted by name; `strict` makes any entry other than OS metadata that is not a valid pin an error.
  ///
  /// # Arguments
  ///
  /// * `strict` - refuse, rather than skip, an entry that is not a valid pin.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if `pins/` or a pin cannot be read, and (when `strict`) [`StoreError::GcRefused`] naming the
  /// first entry that is not a pin.
  fn read_pins(&self, strict: bool) -> Result<Vec<(String, Key)>, StoreError> {
    let dir = self.root.join("pins");
    let mut out = Vec::new();

    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
      let entry = entry.map_err(io(&dir))?;
      let path = entry.path();
      let name = entry.file_name().to_string_lossy().into_owned();

      if manifest::is_os_metadata(&name) {
        continue;
      }

      let is_file = entry.file_type().map_err(io(&path))?.is_file();

      if !is_file || Self::check_pin_name(&name).is_err() {
        if strict {
          return Err(StoreError::GcRefused(format!("{} is not a pin", path.display())));
        }

        tracing::warn!(path = %path.display(), "skipping an entry in pins/ that is not a pin");

        continue;
      }

      let text = fs::read_to_string(&path).map_err(io(&path))?;

      match text.trim().parse() {
        Ok(key) => out.push((name, key)),
        Err(error) if strict => {
          return Err(StoreError::GcRefused(format!(
            "pin {} holds no key ({error})",
            path.display()
          )));
        }
        Err(error) => tracing::warn!(path = %path.display(), %error, "skipping a pin that holds no key"),
      }
    }

    out.sort();

    Ok(out)
  }

  /// Entries of `sub` older than `older_than` whose key (the first 64 characters of the name) no producer holds,
  /// with that key when the name has one. An entry whose age cannot be read (or lies in the future) is not stale.
  ///
  /// # Arguments
  ///
  /// * `sub` - the store subdirectory to list: `tmp` or `quarantine`.
  /// * `older_than` - the minimum age of an entry to report.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the directory cannot be listed or a lock file opened.
  fn old_entries(&self, sub: &str, older_than: Duration) -> Result<Vec<(PathBuf, Option<Key>)>, StoreError> {
    let dir = self.root.join(sub);
    let mut out = Vec::new();

    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
      let entry = entry.map_err(io(&dir))?;
      let path = entry.path();

      if !is_older(&path, older_than) {
        continue;
      }

      let key = entry_key(&entry.file_name().to_string_lossy());

      if let Some(key) = &key
        && self.try_lock(key)?.is_none()
      {
        continue;
      }

      out.push((path, key));
    }

    Ok(out)
  }

  /// Removes one staging or quarantine entry, holding its key's lock if it has one; `false` if a producer holds it.
  ///
  /// # Arguments
  ///
  /// * `path` - the entry: a directory or a stray file.
  /// * `key` - the key it is named after, if any.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the entry cannot be read or removed (an entry already gone is `Ok(false)`).
  fn remove_entry(&self, path: &Path, key: Option<&Key>) -> Result<bool, StoreError> {
    let _lock = match key {
      Some(key) => match self.try_lock(key)? {
        Some(lock) => Some(lock),
        None => return Ok(false),
      },
      None => None,
    };

    let result = if fs::symlink_metadata(path).map_err(io(path))?.is_dir() {
      fs::remove_dir_all(path)
    } else {
      fs::remove_file(path)
    };

    match result {
      Ok(()) => Ok(true),
      Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
      Err(source) => Err(StoreError::Io {
        path: path.to_owned(),
        source,
      }),
    }
  }

  // Safe while producers run: a live producer holds its key's lock (exclusive, or shared for a provisional key in
  // `create_keyed_after`) for as long as its staging exists, and each entry is removed while holding that lock
  // exclusively. An entry not named after a key (a stray file, an older build's staging, some
  // other tool's scratch) is left until it is as old as garbage collection's staging threshold.
  /// Removes every staging entry under `tmp/` whose key no producer holds, at once, and returns how many went.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the staging area cannot be listed or an entry cannot be removed.
  pub fn sweep_staging(&self) -> Result<usize, StoreError> {
    let dir = self.root.join("tmp");
    let unnamed_age = GcOptions::default().staging_older_than;
    let mut removed = 0;

    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
      let entry = entry.map_err(io(&dir))?;
      let path = entry.path();
      let key = entry_key(&entry.file_name().to_string_lossy());

      if key.is_none() && !is_older(&path, unnamed_age) {
        continue;
      }

      if self.remove_entry(&path, key.as_ref())? {
        removed += 1;
      }
    }

    if removed > 0 {
      tracing::info!(removed, "swept staging left by interrupted producers");
    }

    Ok(removed)
  }

  /// Removes artifacts no pin reaches (directly or through recorded inputs) and stale staging directories. Reports
  /// only, unless `options.apply` is set.
  ///
  /// # Arguments
  ///
  /// * `options` - whether to delete, and the ages below which staging and artifacts are spared.
  ///
  /// # Errors
  ///
  /// [`StoreError::GcRefused`] if any manifest or pin is unreadable, since reachability cannot then be known, and
  /// [`StoreError::Io`] if the store cannot be listed or an entry cannot be removed.
  pub fn gc(&self, options: GcOptions) -> Result<GcReport, StoreError> {
    // An unreadable manifest hides the inputs it would keep alive, so nothing can be called unreachable past one.
    let (manifests, unreadable) = self.scan()?;

    if !unreadable.is_empty() {
      let keys: Vec<String> = unreadable.iter().map(Key::to_hex).collect();

      return Err(StoreError::GcRefused(format!(
        "unreadable manifest for {}",
        keys.join(", ")
      )));
    }

    let by_key: std::collections::HashMap<Key, &Manifest> = manifests.iter().map(|m| (m.key, m)).collect();
    let mut reachable = std::collections::HashSet::new();
    let mut stack: Vec<Key> = self.read_pins(true)?.into_iter().map(|(_, key)| key).collect();

    while let Some(key) = stack.pop() {
      if reachable.insert(key)
        && let Some(manifest) = by_key.get(&key)
      {
        stack.extend(manifest.recipe.inputs.iter().copied());
      }
    }

    let mut report = GcReport {
      applied: options.apply,
      ..GcReport::default()
    };

    let now = now_unix_ms();
    let min_age_ms = u64::try_from(options.min_age.as_millis()).unwrap_or(u64::MAX);

    for manifest in &manifests {
      if reachable.contains(&manifest.key) {
        report.kept += 1;
      } else if now.saturating_sub(manifest.created_unix_ms) < min_age_ms {
        report.spared += 1;
      } else {
        report.unreachable.push(manifest.key);
        report.unreachable_bytes += manifest.total_bytes();
      }
    }

    let staging = self.old_entries("tmp", options.staging_older_than)?;
    let quarantine = self.old_entries("quarantine", options.staging_older_than)?;
    report.stale_staging = staging.len();
    report.old_quarantine = quarantine.len();

    if options.apply {
      let mut removed = Vec::with_capacity(report.unreachable.len());

      for key in &report.unreachable {
        // Holding the key's lock keeps a producer from re-creating this key while it is being removed.
        let Some(_lock) = self.try_lock(key)? else {
          report.spared += 1;
          continue;
        };

        let dir = self.object_dir(key);
        fs::remove_dir_all(&dir).map_err(io(&dir))?;

        let _ = fs::remove_file(self.stamp_path(key));
        removed.push(*key);
      }

      report.unreachable = removed;

      for (path, key) in staging.into_iter().chain(quarantine) {
        self.remove_entry(&path, key.as_ref())?;
      }
    }

    Ok(report)
  }

  /// Publishes every local artifact the remote tier lacks. Returns how many were uploaded; 0 without a remote tier.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] or [`StoreError::Json`] if an artifact cannot be read or published to the remote tier, and
  /// [`StoreError::Corrupt`] if a local manifest is unreadable (see [`Store::list`]).
  pub fn push(&self) -> Result<usize, StoreError> {
    let Some(remote) = &self.remote else { return Ok(0) };

    let mut pushed = 0;

    for manifest in self.list()? {
      if !remote.has(&manifest.key)? {
        remote.publish(&manifest, &self.object_dir(&manifest.key))?;
        pushed += 1;
      }
    }

    Ok(pushed)
  }

  /// Counts for status output. Reads every manifest, but hashes nothing.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the store cannot be listed.
  pub fn status(&self) -> Result<StoreStatus, StoreError> {
    let (manifests, unreadable) = self.scan()?;
    let quarantine = self.root.join("quarantine");

    Ok(StoreStatus {
      root: self.root.clone(),
      artifacts: manifests.len(),
      unreadable: unreadable.len(),
      bytes: manifests.iter().map(Manifest::total_bytes).sum(),
      pins: self.pins()?.len(),
      stale_staging: self.old_entries("tmp", GcOptions::default().staging_older_than)?.len(),
      quarantined: fs::read_dir(&quarantine).map_err(io(&quarantine))?.count(),
      remote: self.remote.as_ref().map(|tier| tier.describe()),
    })
  }
}
