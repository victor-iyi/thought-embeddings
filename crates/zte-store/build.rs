//! Fingerprints the workspace's `Cargo.lock` so every artifact key carries the producer's dependency closure.
//!
//! A library upgrade changes the lock file, which changes this hash, which changes every key that names a producer:
//! nothing computed under the old dependencies can be served as if it came from the new ones.

use std::path::Path;

fn main() {
  let lock = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock");
  println!("cargo:rerun-if-changed={}", lock.display());
  let hash = std::fs::read(&lock).map_or_else(
    |_| "no-lockfile".to_owned(),
    |bytes| blake3::hash(&bytes).to_hex().to_string(),
  );
  println!("cargo:rustc-env=ZTE_LOCK_HASH={hash}");
}
