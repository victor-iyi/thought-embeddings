//! Fingerprints the workspace's `Cargo.lock` so every artifact key carries its producer's dependency closure.
//!
//! Two fingerprints are emitted: `THE_LOCK_HASH`, the whole lock (the conservative closure of `Producer::built_in`),
//! and `closures.rs` in `OUT_DIR`, the hash of each workspace package's own normal and build dependency subgraph (used
//! by `producer!`), so an upgrade re-keys only the artifacts of crates that link the upgraded package.

use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

#[path = "src/lockfile.rs"]
#[allow(dead_code, reason = "the unit tests use items the build script does not")]
mod lockfile;

/// The first `Cargo.lock` at or above `start`: the lock of the workspace this crate is built in.
///
/// # Arguments
///
/// * `start` - the crate's manifest directory.
fn find_lock(start: &Path) -> Option<PathBuf> {
  start
    .ancestors()
    .map(|dir| dir.join("Cargo.lock"))
    .find(|lock| lock.is_file())
}

/// Emits `THE_LOCK_HASH` and writes `closures.rs`, watching the lock, this script's parser and every member manifest.
///
/// # Errors
///
/// An environment variable Cargo sets is missing, the lock or a manifest cannot be read or parsed, a dependency does
/// not resolve, or `closures.rs` cannot be written.
fn main() -> Result<(), Box<dyn Error>> {
  println!("cargo:rerun-if-changed=src/lockfile.rs");

  let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")?;
  let lock = find_lock(Path::new(&manifest_dir));

  let (hash, closures) = if let Some(lock) = &lock {
    println!("cargo:rerun-if-changed={}", lock.display());

    let text = std::fs::read_to_string(lock)?;
    let root = lock.parent().ok_or("Cargo.lock has no parent directory")?;
    let (dev_only, manifests) = lockfile::workspace_dev_only(root)?;

    for manifest in &manifests {
      println!("cargo:rerun-if-changed={}", manifest.display());
    }

    let closures = lockfile::closures(&lockfile::parse(&text)?, &dev_only)?;

    (blake3::hash(text.as_bytes()).to_hex().to_string(), closures)
  } else {
    // Without a lock no key can cover dependencies: say so loudly rather than key everything by a constant.
    println!(
      "cargo:warning=the-store found no Cargo.lock above {manifest_dir}: `Producer::built_in` keys will not cover \
         dependency upgrades, and `producer!` will not compile"
    );

    ("no-lockfile".to_owned(), std::collections::BTreeMap::new())
  };

  println!("cargo:rustc-env=THE_LOCK_HASH={hash}");

  let mut table = String::from("/// Each workspace package's dependency-closure hash, sorted by package name.\n");
  table.push_str("pub(crate) const CLOSURES: &[(&str, &str)] = &[\n");

  for (package, closure) in &closures {
    writeln!(table, "  ({package:?}, {closure:?}),")?;
  }

  table.push_str("];\n");

  let out = Path::new(&std::env::var("OUT_DIR")?).join("closures.rs");
  std::fs::write(out, table)?;

  Ok(())
}
