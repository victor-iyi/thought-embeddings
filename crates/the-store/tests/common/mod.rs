//! Helpers shared by the store's integration tests.

#![allow(dead_code, reason = "each test binary uses a different subset")]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use the_store::{
  Artifact, BoxError, DirTier, FileEntry, GcOptions, Key, Manifest, Recipe, Store, StoreError, Tier, producer,
};

/// What every test returns: any error fails it.
pub(crate) type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Garbage collection that spares nothing for its age: every unreachable artifact and every leftover entry goes.
pub(crate) const COLLECT_ALL: GcOptions = GcOptions {
  apply: true,
  staging_older_than: Duration::ZERO,
  min_age: Duration::ZERO,
};

/// The same, reporting only.
pub(crate) const REPORT_ALL: GcOptions = GcOptions {
  apply: false,
  ..COLLECT_ALL
};

/// A recipe of `kind` with `params`, made by a test producer.
pub(crate) fn recipe(kind: &str, params: &serde_json::Value) -> Result<Recipe, StoreError> {
  Recipe::new(kind, producer!("test/lifecycle", 1)).params(params)
}

/// A recipe of `kind` with empty parameters: for tests that tell their artifacts apart by kind alone.
pub(crate) fn named(kind: &str) -> Result<Recipe, StoreError> {
  recipe(kind, &serde_json::json!({}))
}

/// A producer that writes `text` to the one file `value.txt`.
pub(crate) fn writes(text: &'static str) -> impl FnOnce(&Path) -> Result<(), BoxError> + Send {
  move |dir| {
    fs::write(dir.join("value.txt"), text)?;
    Ok(())
  }
}

/// Sets a file's or directory's modification time `hours` into the past.
pub(crate) fn age(path: &Path, hours: u64) -> Result<(), std::io::Error> {
  let when = std::time::SystemTime::now() - std::time::Duration::from_hours(hours);
  fs::File::open(path)?.set_modified(when)
}

/// Rewrites the manifest of `artifact` as if it had been published at `created_unix_ms`, so a test can choose the
/// order listings and garbage collection see, ties included.
pub(crate) fn published_at(artifact: &Artifact, created_unix_ms: u64) -> Result<(), StoreError> {
  let mut manifest = artifact.manifest.clone();
  manifest.created_unix_ms = created_unix_ms;

  manifest.write(&artifact.dir)
}

/// Runs `work` on a rayon pool of exactly `threads` threads, so a test can show a result does not depend on them.
pub(crate) fn on_threads<T: Send>(
  threads: usize,
  work: impl FnOnce() -> T + Send,
) -> Result<T, rayon::ThreadPoolBuildError> {
  Ok(
    rayon::ThreadPoolBuilder::new()
      .num_threads(threads)
      .build()?
      .install(work),
  )
}

/// How many entries `sub` of the store's root holds (`tmp`, `quarantine`, ...).
pub(crate) fn entries(store: &Store, sub: &str) -> Result<usize, std::io::Error> {
  Ok(fs::read_dir(store.root().join(sub))?.count())
}

/// How many entries the store's staging area holds.
pub(crate) fn tmp_entries(store: &Store) -> Result<usize, std::io::Error> {
  entries(store, "tmp")
}

/// Where a store, or a directory tier, rooted at `root` keeps the artifact `key`: for tests that reach behind the API
/// to damage a copy, or to put something in its place.
pub(crate) fn object_dir(root: &Path, key: &Key) -> PathBuf {
  root.join("objects").join(key.shard()).join(key.to_hex())
}

/// The lock file a producer, a fetcher or a collection of `key` holds in the store rooted at `root`.
pub(crate) fn lock_path(root: &Path, key: &Key) -> PathBuf {
  root.join("locks").join(format!("{key}.lock"))
}

/// Checks that `entry` records the size and BLAKE3 of the file it names under `dir`.
pub(crate) fn assert_entry_matches_disk(dir: &Path, entry: &FileEntry) -> TestResult {
  let bytes = fs::read(dir.join(&entry.path))?;
  assert_eq!(entry.bytes, bytes.len() as u64, "{}", entry.path);
  assert_eq!(entry.blake3, Key::from(blake3::hash(&bytes)), "{}", entry.path);

  Ok(())
}

/// A producer that writes a small tree: `a.txt` holding `text`, and a file one directory down.
pub(crate) fn write(text: &'static str) -> impl FnOnce(&Path) -> Result<(), BoxError> {
  move |dir| {
    fs::create_dir_all(dir.join("nested"))?;
    fs::write(dir.join("a.txt"), text)?;
    fs::write(dir.join("nested/b.bin"), [1_u8, 2, 3])?;

    Ok(())
  }
}

/// A recipe every store in a test computes the same key for, published as `Determinism::Recipe`: the first copy on
/// the tier wins.
pub(crate) fn shared(round: usize) -> Result<the_store::Recipe, StoreError> {
  recipe("tiers.shared", &serde_json::json!({ "round": round }))
}

/// A [`DirTier`] that counts fetches and can hold an upload until it is released.
pub(crate) struct Watched {
  /// The tier every call goes to.
  pub(crate) inner: DirTier,
  /// How many fetches were asked for.
  pub(crate) fetches: Arc<AtomicUsize>,
  /// Once set, each upload waits for a message here before it goes on.
  pub(crate) hold_publish: Option<Mutex<mpsc::Receiver<()>>>,
  /// Once set, each upload sends a message here as it starts.
  pub(crate) publishing: Option<Mutex<mpsc::Sender<()>>>,
}

impl Watched {
  pub(crate) fn new(inner: DirTier) -> Self {
    Self {
      inner,
      fetches: Arc::new(AtomicUsize::new(0)),
      hold_publish: None,
      publishing: None,
    }
  }
}

impl Tier for Watched {
  fn describe(&self) -> String {
    self.inner.describe()
  }

  fn has(&self, key: &Key) -> Result<bool, StoreError> {
    self.inner.has(key)
  }

  fn manifest(&self, key: &Key) -> Result<Option<Manifest>, StoreError> {
    self.inner.manifest(key)
  }

  fn fetch(&self, key: &Key, dest: &Path) -> Result<bool, StoreError> {
    self.fetches.fetch_add(1, Ordering::SeqCst);
    self.inner.fetch(key, dest)
  }

  fn publish(&self, manifest: &Manifest, dir: &Path) -> Result<(), StoreError> {
    if let (Some(started), Some(hold)) = (&self.publishing, &self.hold_publish) {
      let _ = started.lock().map(|sender| sender.send(()));
      let _ = hold.lock().map(|receiver| receiver.recv());
    }

    self.inner.publish(manifest, dir)
  }
}
