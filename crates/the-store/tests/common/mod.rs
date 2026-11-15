//! Helpers shared by the store's integration tests.

#![allow(dead_code, reason = "each test binary uses a different subset")]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use the_store::{Artifact, BoxError, FileEntry, GcOptions, Key, Recipe, Store, StoreError, producer};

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
