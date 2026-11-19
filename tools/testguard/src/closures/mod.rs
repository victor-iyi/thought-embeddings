//! `testguard closures`: writes `closures.lock`, checks it against the files it fingerprints, or verifies every closure.
//!
//! The check reads three kinds of file and never starts cargo, so it runs where cargo's cache lacks the crates of
//! other platforms. Writing and verifying run `cargo tree --target all` for every workspace package and need them.
//! The closure code is the store's own, compiled here by path: this tool must not depend on `the-store`, whose
//! build stops on the very file this tool rewrites.

use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::Path;
use std::process::ExitCode;

use anyhow::Context as _;

#[path = "../../../../crates/the-store/src/lockfile/closure.rs"]
mod closure;
#[path = "../../../../crates/the-store/src/lockfile/manifests.rs"]
mod manifests;

use manifests::{CLOSURES_LOCK, Locked};

/// What `testguard closures` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
  /// Computes every closure with cargo and writes `closures.lock`.
  Write,
  /// Compares the file's `lock` and `manifests` lines with the files on disk; no cargo.
  Check,
  /// Checks, then computes every closure with cargo and compares it with the file.
  Verify,
}

/// The cargo to run: the one that started this tool, else `cargo` on the path.
fn cargo() -> OsString {
  std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into())
}

/// The first 12 characters of a hash, as tables print it.
fn short(hash: &str) -> &str {
  hash.get(..12).unwrap_or(hash)
}

/// Each package whose closure differs between `recorded` and `fresh`, one line each, with the packages it gained and
/// lost; empty when every closure matches.
pub(crate) fn diff(recorded: &Locked, fresh: &Locked) -> String {
  let mut out = String::new();
  let names: std::collections::BTreeSet<&String> = recorded.closures.keys().chain(fresh.closures.keys()).collect();

  // Writing to a `String` cannot fail, so the results of `write!` below are dropped.
  for name in names {
    match (recorded.closures.get(name), fresh.closures.get(name)) {
      (Some(_), None) => {
        let _ = writeln!(out, "{name}: in {CLOSURES_LOCK}, not in the workspace");
      }
      (None, Some(entry)) => {
        let _ = writeln!(out, "{name}: new, {} packages", entry.packages);
      }
      (Some(old), Some(new)) if old != new => {
        let gained: Vec<&String> = new.list.iter().filter(|row| !old.list.contains(row)).collect();
        let lost: Vec<&String> = old.list.iter().filter(|row| !new.list.contains(row)).collect();

        let _ = write!(
          out,
          "{name}: {} -> {}, {} -> {} packages",
          short(&old.hash),
          short(&new.hash),
          old.packages,
          new.packages
        );

        for row in gained {
          let _ = write!(out, ", +{row}");
        }

        for row in lost {
          let _ = write!(out, ", -{row}");
        }

        out.push('\n');
      }
      _ => {}
    }
  }

  out
}

/// Runs `testguard closures` on the workspace at `root`; the exit code says whether the file is current.
///
/// # Errors
///
/// `closures.lock` cannot be written, or cargo fails while writing or verifying (the message says how to fix it).
pub(crate) fn run(root: &Path, mode: Mode) -> anyhow::Result<ExitCode> {
  let path = root.join(CLOSURES_LOCK);

  if mode == Mode::Write {
    // The file before, stale or not, to say which closures moved.
    let previous = std::fs::read_to_string(&path)
      .ok()
      .and_then(|text| manifests::parse_locked(&text).ok());

    let fresh = closure::fresh(&cargo(), root).map_err(anyhow::Error::msg)?;

    testguard::fsio::write_atomic(&path, closure::render(&fresh))
      .with_context(|| format!("writing {}", path.display()))?;

    println!("wrote {} with {} closures", path.display(), fresh.closures.len());

    match previous {
      Some(previous) => print!("{}", diff(&previous, &fresh)),
      None => println!("no readable {CLOSURES_LOCK} before: every closure is new"),
    }

    return Ok(ExitCode::SUCCESS);
  }

  let checked = manifests::check(root);

  let recorded = match checked {
    Ok((recorded, _)) => recorded,
    Err(message) => {
      eprintln!("testguard: {message}");

      return Ok(ExitCode::FAILURE);
    }
  };

  if mode == Mode::Check {
    println!("{CLOSURES_LOCK} is current: {} closures", recorded.closures.len());

    return Ok(ExitCode::SUCCESS);
  }

  let fresh = closure::fresh(&cargo(), root).map_err(anyhow::Error::msg)?;
  let differences = diff(&recorded, &fresh);

  if differences.is_empty() {
    println!(
      "every closure in {CLOSURES_LOCK} is what cargo computes: {} closures",
      fresh.closures.len()
    );

    Ok(ExitCode::SUCCESS)
  } else {
    eprint!("{differences}");
    eprintln!(
      "testguard: {CLOSURES_LOCK} differs from what cargo computes; run `{}`",
      manifests::WRITE_COMMAND
    );

    Ok(ExitCode::FAILURE)
  }
}

#[cfg(test)]
mod tests;
