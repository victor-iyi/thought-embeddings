//! The local store: content-addressed artifacts on disk, verified on read, produced at most once.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::error::{BoxError, StoreError, io, json};
use crate::key::{Key, Recipe};
use crate::manifest::{self, Determinism, FORMAT, MANIFEST, Manifest, safe_path};
use crate::tier::Tier;

/// How an artifact was obtained.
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

/// How a read was verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verification {
  /// Every file was hashed and matched its manifest.
  Hashed,
  /// Every file's size, modification and change times and inode matched the stamp written the last time it was
  /// hashed, so it was not hashed again.
  Stamped,
}

/// A published, verified artifact.
#[derive(Clone, Debug)]
pub struct Artifact {
  /// Its manifest.
  pub manifest: Manifest,
  /// Its directory in the local store.
  pub dir: PathBuf,
}

impl Artifact {
  /// The artifact's key.
  #[must_use]
  pub fn key(&self) -> Key {
    self.manifest.key
  }

  /// Absolute path of one of the artifact's files. Fails for a path that is absolute or leaves the artifact.
  pub fn path(&self, relative: &str) -> Result<PathBuf, StoreError> {
    Ok(self.dir.join(safe_path(relative)?))
  }
}

/// Counts for `zte-rs store status`.
#[derive(Clone, Debug, Serialize)]
pub struct StoreStatus {
  /// The store's root directory.
  pub root: PathBuf,
  /// Number of published artifacts.
  pub artifacts: usize,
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

/// Options for garbage collection.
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

/// What garbage collection found (and removed, when applied).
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
  path: String,
  bytes: u64,
  mtime_ns: u128,
  ctime_ns: i128,
  inode: u64,
}

#[derive(Debug, Serialize, Deserialize)]
struct Stamp {
  manifest: Key,
  files: Vec<FileStamp>,
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

/// A name no other staging directory, in this or any other process, will use.
pub(crate) fn unique_name(key: &Key) -> String {
  let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos());
  let count = COUNTER.fetch_add(1, Ordering::Relaxed);
  format!("{}-{}-{nanos}-{count}", &key.to_hex()[..16], std::process::id())
}

fn now_unix_ms() -> u64 {
  let millis = SystemTime::now()
    .duration_since(UNIX_EPOCH)
    .map_or(0, |d| d.as_millis());
  u64::try_from(millis).unwrap_or(u64::MAX)
}

fn file_stamp(relative: &str, path: &Path) -> Result<FileStamp, StoreError> {
  let meta = fs::metadata(path).map_err(io(path))?;
  let mtime_ns = meta
    .modified()
    .map_err(io(path))?
    .duration_since(UNIX_EPOCH)
    .map_or(0, |d| d.as_nanos());
  #[cfg(unix)]
  let (ctime_ns, inode) = {
    use std::os::unix::fs::MetadataExt;
    (
      i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
      meta.ino(),
    )
  };
  #[cfg(not(unix))]
  let (ctime_ns, inode) = (0, 0);
  Ok(FileStamp {
    path: relative.to_owned(),
    bytes: meta.len(),
    mtime_ns,
    ctime_ns,
    inode,
  })
}

/// A staging directory that removes itself unless it was renamed into place.
struct Staging(PathBuf);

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
/// `stamps/` (verification stamps) and `quarantine/` (artifacts that failed verification).
#[derive(Clone)]
pub struct Store {
  root: PathBuf,
  remote: Option<Arc<dyn Tier>>,
  lock_poll: Duration,
}

impl std::fmt::Debug for Store {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Store")
      .field("root", &self.root)
      .field("remote", &self.remote.as_ref().map(|tier| tier.describe()))
      .finish_non_exhaustive()
  }
}

/// Holds the operating system's exclusive lock on a per-key lock file. The lock is released when this is dropped, and
/// by the operating system if the process dies, so a crashed producer never leaves a key locked. The lock file itself
/// is never deleted: deleting it would let two processes lock two different files of the same name.
struct KeyLock {
  _file: fs::File,
}

impl Store {
  /// Opens (and creates if needed) a store rooted at `root`.
  pub fn open(root: impl Into<PathBuf>) -> Result<Self, StoreError> {
    let root = root.into();
    for sub in ["objects", "tmp", "locks", "pins", "stamps", "quarantine"] {
      let path = root.join(sub);
      fs::create_dir_all(&path).map_err(io(&path))?;
    }
    Ok(Self {
      root,
      remote: None,
      lock_poll: Duration::from_millis(50),
    })
  }

  /// Adds a remote tier: misses are fetched from it, and new artifacts are published to it.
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

  fn object_dir(&self, key: &Key) -> PathBuf {
    self.root.join("objects").join(key.shard()).join(key.to_hex())
  }

  fn stamp_path(&self, key: &Key) -> PathBuf {
    self.root.join("stamps").join(format!("{key}.json"))
  }

  /// Whether a complete copy of `key` is in the local store (not verified).
  #[must_use]
  pub fn contains(&self, key: &Key) -> bool {
    self.object_dir(key).join(MANIFEST).is_file()
  }

  /// Returns the artifact for `key`, from the local store or else the remote tier, verified.
  pub fn get(&self, key: &Key) -> Result<Option<Artifact>, StoreError> {
    Ok(self.lookup(key)?.map(|(artifact, _)| artifact))
  }

  fn lookup(&self, key: &Key) -> Result<Option<(Artifact, Outcome)>, StoreError> {
    if self.contains(key) {
      match self.verify(key, false) {
        Ok(_) => {
          let dir = self.object_dir(key);
          let manifest = Manifest::read_for(&dir, key)?;
          return Ok(Some((Artifact { manifest, dir }, Outcome::Hit)));
        }
        // Quarantined: fall through and fetch or produce it afresh.
        Err(StoreError::Corrupt { .. }) => {}
        Err(error) => return Err(error),
      }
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
    let checked = Manifest::read_for(&staging, key).and_then(|manifest| Self::check_files(&manifest, &staging));
    if let Err(error) = checked {
      tracing::warn!(%key, %error, "remote copy failed verification; treating as a miss");
      return Ok(None);
    }
    let outcome = if self.install(&staging, key)? {
      Outcome::Fetched
    } else {
      Outcome::Hit
    };
    let dir = self.object_dir(key);
    let manifest = Manifest::read_for(&dir, key)?;
    if outcome == Outcome::Fetched {
      // These are the bytes just hashed in staging, renamed into place: stamp them rather than hash them again.
      self.write_stamp(&manifest)?;
    } else {
      // Another reader installed its own copy first; that copy has not been checked by this one.
      self.verify(key, true)?;
    }
    Ok(Some((Artifact { manifest, dir }, outcome)))
  }

  /// Returns the artifact for `recipe`, producing it with `produce` only if neither the local store nor the remote
  /// tier has it.
  ///
  /// `produce` receives an empty staging directory and writes the artifact's files into it. Nothing is visible to
  /// readers until the files are hashed, the manifest is written last and the directory is renamed into place. Only
  /// one producer per key runs at a time on this machine; a second caller waits and then reuses the result.
  pub fn get_or_create<F>(
    &self,
    recipe: &Recipe,
    determinism: Determinism,
    produce: F,
  ) -> Result<(Artifact, Outcome), StoreError>
  where
    F: FnOnce(&Path) -> Result<(), BoxError>,
  {
    let key = recipe.key();
    if let Some(found) = self.lookup(&key)? {
      return Ok(found);
    }
    let Some(_lock) = self.lock(&key)? else {
      // Another producer finished while we waited.
      return self.lookup(&key)?.ok_or(StoreError::Corrupt {
        key,
        path: MANIFEST.to_owned(),
      });
    };
    if let Some(found) = self.lookup(&key)? {
      return Ok(found);
    }

    let staging = self.staging_dir(&key)?;
    let started = Instant::now();
    if let Err(source) = produce(&staging) {
      return Err(StoreError::Producer { key, source });
    }
    let wall_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let files = manifest::hash_files(&staging, &manifest::list_files(&staging)?)?;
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
    manifest.write(&staging)?;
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
    let outcome = if self.install(&staging, &key)? {
      Outcome::Created
    } else {
      Outcome::Raced
    };
    let dir = self.object_dir(&key);
    let artifact = Artifact {
      manifest: Manifest::read_for(&dir, &key)?,
      dir,
    };
    if outcome == Outcome::Raced && determinism == Determinism::Exact && artifact.manifest.output != manifest.output {
      return Err(StoreError::Nondeterministic {
        key,
        local: manifest.output,
        remote: artifact.manifest.output,
      });
    }
    self.write_stamp(&artifact.manifest)?;
    self.publish_remote(&artifact);
    Ok((artifact, outcome))
  }

  fn publish_remote(&self, artifact: &Artifact) {
    let Some(remote) = &self.remote else { return };
    if let Err(error) = remote.publish(&artifact.manifest, &artifact.dir) {
      // The local copy is complete and verified; a failed upload is retried by `zte-rs store push`.
      tracing::warn!(key = %artifact.manifest.key, %error, "publishing to the remote tier failed");
    }
  }

  fn staging_dir(&self, key: &Key) -> Result<Staging, StoreError> {
    let path = self.root.join("tmp").join(unique_name(key));
    fs::create_dir_all(&path).map_err(io(&path))?;
    Ok(Staging(path))
  }

  /// Renames a complete staging directory into place. Returns `false` when another copy was already there, in which
  /// case the staging copy is discarded and the existing one kept.
  fn install(&self, staging: &Path, key: &Key) -> Result<bool, StoreError> {
    let target = self.object_dir(key);
    if let Some(parent) = target.parent() {
      fs::create_dir_all(parent).map_err(io(parent))?;
    }
    for attempt in 0..2 {
      match fs::rename(staging, &target) {
        Ok(()) => return Ok(true),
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

  fn lock_path(&self, key: &Key) -> PathBuf {
    self.root.join("locks").join(format!("{key}.lock"))
  }

  /// Tries the per-key lock once. `None` means another producer (in this or another process) holds it.
  fn try_lock(&self, key: &Key) -> Result<Option<KeyLock>, StoreError> {
    let path = self.lock_path(key);
    let file = fs::OpenOptions::new()
      .write(true)
      .create(true)
      .truncate(false)
      .open(&path)
      .map_err(io(&path))?;
    match file.try_lock() {
      Ok(()) => Ok(Some(KeyLock { _file: file })),
      Err(fs::TryLockError::WouldBlock) => Ok(None),
      Err(fs::TryLockError::Error(source)) => Err(StoreError::Io { path, source }),
    }
  }

  /// Takes the per-key lock, waiting for another producer if needed, or returns `None` if the artifact appeared while
  /// waiting.
  fn lock(&self, key: &Key) -> Result<Option<KeyLock>, StoreError> {
    let started = Instant::now();
    let mut next_report = Duration::from_secs(10);
    loop {
      if let Some(lock) = self.try_lock(key)? {
        return Ok(Some(lock));
      }
      if self.contains(key) {
        return Ok(None);
      }
      if started.elapsed() >= next_report {
        tracing::info!(%key, waited_s = started.elapsed().as_secs(), "waiting for another producer of this key");
        next_report *= 2;
      }
      std::thread::sleep(self.lock_poll);
    }
  }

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

  fn current_stamp(&self, manifest: &Manifest) -> Result<Stamp, StoreError> {
    let dir = self.object_dir(&manifest.key);
    let (_, manifest_hash) = manifest::hash_file(&dir.join(MANIFEST))?;
    let mut files = Vec::with_capacity(manifest.files.len());
    for file in &manifest.files {
      files.push(file_stamp(&file.path, &dir.join(safe_path(&file.path)?))?);
    }
    Ok(Stamp {
      manifest: manifest_hash,
      files,
    })
  }

  fn write_stamp(&self, manifest: &Manifest) -> Result<(), StoreError> {
    let stamp = self.current_stamp(manifest)?;
    let path = self.stamp_path(&manifest.key);
    let text = serde_json::to_vec(&stamp).map_err(json(&path))?;
    fs::write(&path, text).map_err(io(&path))
  }

  /// Verifies a local artifact against its manifest.
  ///
  /// Unless `force` is set, a file whose stamp (size, times, inode) matches the one from its last full verification
  /// is not hashed again. A failed verification moves the artifact to `quarantine/` and returns
  /// [`StoreError::Corrupt`], so the next request produces or fetches it afresh.
  ///
  /// Only evidence of corruption quarantines: a file that does not match, an extra or missing file, or a manifest that
  /// does not parse or does not describe `key`. An I/O error (too many open files, say) is returned as it is and the
  /// artifact stays.
  pub fn verify(&self, key: &Key, force: bool) -> Result<Verification, StoreError> {
    let dir = self.object_dir(key);
    let manifest = match Manifest::read_for(&dir, key) {
      Ok(manifest) => manifest,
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
    if !force {
      let stamp_path = self.stamp_path(key);
      if let Ok(text) = fs::read(&stamp_path)
        && let Ok(stamp) = serde_json::from_slice::<Stamp>(&text)
        && let Ok(current) = self.current_stamp(&manifest)
        && stamp.manifest == current.manifest
        && stamp.files == current.files
        // A stamped read still lists the directory, so an added file is noticed.
        && manifest::list_files(&dir)?.iter().map(String::as_str).eq(manifest.files.iter().map(|f| f.path.as_str()))
      {
        return Ok(Verification::Stamped);
      }
    }
    match Self::check_files(&manifest, &dir) {
      Ok(()) => {}
      Err(error @ StoreError::Corrupt { .. }) => {
        self.quarantine(key)?;
        return Err(error);
      }
      Err(error) => return Err(error),
    }
    self.write_stamp(&manifest)?;
    Ok(Verification::Hashed)
  }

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

  /// Every published artifact's manifest.
  pub fn list(&self) -> Result<Vec<Manifest>, StoreError> {
    let objects = self.root.join("objects");
    let mut out = Vec::new();
    for shard in fs::read_dir(&objects).map_err(io(&objects))? {
      let shard = shard.map_err(io(&objects))?.path();
      if !shard.is_dir() {
        continue;
      }
      for entry in fs::read_dir(&shard).map_err(io(&shard))? {
        let dir = entry.map_err(io(&shard))?.path();
        if dir.join(MANIFEST).is_file() {
          out.push(Manifest::read(&dir)?);
        }
      }
    }
    out.sort_by_key(|manifest| manifest.created_unix_ms);
    Ok(out)
  }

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

  /// Pins an artifact so garbage collection keeps it and everything it was computed from.
  pub fn pin(&self, name: &str, key: &Key) -> Result<(), StoreError> {
    Self::check_pin_name(name)?;
    let path = self.root.join("pins").join(name);
    fs::write(&path, key.to_hex()).map_err(io(&path))
  }

  /// Removes a pin.
  pub fn unpin(&self, name: &str) -> Result<(), StoreError> {
    Self::check_pin_name(name)?;
    let path = self.root.join("pins").join(name);
    if !path.is_file() {
      return Err(StoreError::PinNotFound(name.to_owned()));
    }
    fs::remove_file(&path).map_err(io(&path))
  }

  /// All pins, sorted by name.
  pub fn pins(&self) -> Result<Vec<(String, Key)>, StoreError> {
    let dir = self.root.join("pins");
    let mut out = Vec::new();
    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
      let path = entry.map_err(io(&dir))?.path();
      let text = fs::read_to_string(&path).map_err(io(&path))?;
      let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
      out.push((name, text.trim().parse()?));
    }
    out.sort();
    Ok(out)
  }

  /// Key prefixes (the first 16 hex digits, as in staging names) whose lock some producer holds right now.
  fn locked_prefixes(&self) -> Result<std::collections::HashSet<String>, StoreError> {
    let dir = self.root.join("locks");
    let mut out = std::collections::HashSet::new();
    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
      let name = entry.map_err(io(&dir))?.file_name().to_string_lossy().into_owned();
      if let Some(hex) = name.strip_suffix(".lock")
        && let Ok(key) = hex.parse::<Key>()
        && self.try_lock(&key)?.is_none()
      {
        out.insert(hex[..16].to_owned());
      }
    }
    Ok(out)
  }

  /// Entries of `sub` older than `older_than`, skipping those whose key prefix is in `locked`. An entry whose age
  /// cannot be read (or lies in the future) is not treated as stale.
  fn old_entries(
    &self,
    sub: &str,
    older_than: Duration,
    locked: &std::collections::HashSet<String>,
  ) -> Result<Vec<PathBuf>, StoreError> {
    let dir = self.root.join(sub);
    let mut out = Vec::new();
    for entry in fs::read_dir(&dir).map_err(io(&dir))? {
      let path = entry.map_err(io(&dir))?.path();
      let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
      if name.get(..16).is_some_and(|prefix| locked.contains(prefix)) {
        continue;
      }
      let age = fs::metadata(&path)
        .and_then(|meta| meta.modified())
        .ok()
        .and_then(|t| t.elapsed().ok());
      if age.is_some_and(|age| age >= older_than) {
        out.push(path);
      }
    }
    Ok(out)
  }

  /// Removes artifacts no pin reaches (directly or through recorded inputs) and stale staging directories. Reports
  /// only, unless `options.apply` is set.
  pub fn gc(&self, options: GcOptions) -> Result<GcReport, StoreError> {
    let manifests = self.list()?;
    let by_key: std::collections::HashMap<Key, &Manifest> = manifests.iter().map(|m| (m.key, m)).collect();
    let mut reachable = std::collections::HashSet::new();
    let mut stack: Vec<Key> = self.pins()?.into_iter().map(|(_, key)| key).collect();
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
    let locked = self.locked_prefixes()?;
    let staging = self.old_entries("tmp", options.staging_older_than, &locked)?;
    let quarantine = self.old_entries("quarantine", options.staging_older_than, &locked)?;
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
      for path in staging.into_iter().chain(quarantine) {
        fs::remove_dir_all(&path).map_err(io(&path))?;
      }
    }
    Ok(report)
  }

  /// Publishes every local artifact the remote tier lacks. Returns how many were uploaded.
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

  /// Counts for status output.
  pub fn status(&self) -> Result<StoreStatus, StoreError> {
    let manifests = self.list()?;
    let quarantine = self.root.join("quarantine");
    Ok(StoreStatus {
      root: self.root.clone(),
      artifacts: manifests.len(),
      bytes: manifests.iter().map(Manifest::total_bytes).sum(),
      pins: self.pins()?.len(),
      stale_staging: self
        .old_entries("tmp", GcOptions::default().staging_older_than, &self.locked_prefixes()?)?
        .len(),
      quarantined: fs::read_dir(&quarantine).map_err(io(&quarantine))?.count(),
      remote: self.remote.as_ref().map(|tier| tier.describe()),
    })
  }
}
