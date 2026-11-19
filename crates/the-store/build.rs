//! Embeds each workspace package's closure, read from `closures.lock`, and stops the build when that file is stale.
//!
//! Two fingerprints are emitted: `THE_LOCK_HASH`, the whole lock (the conservative closure of `Producer::built_in`),
//! and `closures.rs` in `OUT_DIR`, each workspace package's closure (used by `producer!`). The file's `lock` and
//! `manifests` lines must be the hashes of `Cargo.lock` and of the manifests on disk, or the build stops and names the
//! command that writes the file again. Cargo is never started from here: the closures were computed when the file was
//! written.

use std::error::Error;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

// The same file testguard compiles to write and check `closures.lock`, so the two hash alike.
#[path = "src/lockfile/manifests.rs"]
mod manifests;

/// The first `Cargo.lock` at or above `start` (the crate's manifest directory): the lock of the workspace this crate
/// is built in.
fn find_lock(start: &Path) -> Option<PathBuf> {
  start
    .ancestors()
    .map(|dir| dir.join("Cargo.lock"))
    .find(|lock| lock.is_file())
}

/// Emits `THE_LOCK_HASH` and writes `closures.rs`, watching `closures.lock`, the lock, the manifests and the checker.
///
/// # Errors
///
/// An environment variable Cargo sets is missing, or `closures.rs` cannot be written. A stale or missing
/// `closures.lock` stops the build through `cargo::error`, with the command to run.
fn main() -> Result<(), Box<dyn Error>> {
  println!("cargo:rerun-if-changed=src/lockfile/manifests.rs");

  let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")?;
  let mut table = String::from("/// Each workspace package's closure hash, sorted by package name.\n");

  let hash = if let Some(lock) = find_lock(Path::new(&manifest_dir)) {
    let root = lock.parent().ok_or("Cargo.lock has no parent directory")?;

    println!("cargo:rerun-if-changed={}", lock.display());
    println!(
      "cargo:rerun-if-changed={}",
      root.join(manifests::CLOSURES_LOCK).display()
    );

    let (locked, watched) = match manifests::check(root) {
      Ok(checked) => checked,
      Err(message) => {
        // The manifests are not known yet; a failed build script runs again on the next build anyway. Cargo reads
        // one line as the error, so a message is folded into one before it is handed over.
        let message: Vec<&str> = message.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
        println!("cargo::error={}", message.join(" "));

        return Ok(());
      }
    };

    for manifest in &watched {
      println!("cargo:rerun-if-changed={}", manifest.display());
    }

    table.push_str("pub(crate) const CLOSURES: &[(&str, &str)] = &[\n");

    for (package, entry) in &locked.closures {
      writeln!(
        table,
        "  ({package:?}, {:?}), // {} packages",
        entry.hash, entry.packages
      )?;
    }

    locked.lock
  } else {
    // Without a lock no key can cover dependencies: say so loudly rather than key everything by a constant.
    println!(
      "cargo:warning=the-store found no Cargo.lock above {manifest_dir}: `Producer::built_in` keys will not cover \
         dependency upgrades, and `producer!` will not compile"
    );

    table.push_str("pub(crate) const CLOSURES: &[(&str, &str)] = &[\n");

    "no-lockfile".to_owned()
  };

  table.push_str("];\n");

  println!("cargo:rustc-env=THE_LOCK_HASH={hash}");

  let out = Path::new(&std::env::var("OUT_DIR")?).join("closures.rs");
  std::fs::write(out, table)?;

  Ok(())
}
