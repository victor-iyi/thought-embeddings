//! What this crate's examples share: where the committed fixture lies, and the workspace that holds it.

// Not `expect`: which helpers go unused differs from one example to the next.
#![allow(dead_code, reason = "each example uses a different subset")]

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// The committed fixture, relative to the workspace root: two tiny ZuCo 1.0 results files, a few KB each. The
/// `zuco_fixture` example writes them.
pub const FIXTURES: &str = "bindings/python/tests/fixtures/zuco";

/// The reference digests of the committed fixture, relative to the workspace root, as `tools/parity` wrote them.
pub const FIXTURE_REFERENCES: &str = "bindings/python/tests/fixtures/zuco-parity";

/// The path `relative` to the workspace root. The root is found from this crate's folder, so an example runs the
/// same from any working directory.
///
/// # Errors
///
/// If this crate does not lie inside the workspace.
pub fn in_workspace(relative: &str) -> Result<PathBuf> {
  let root = the_store::find_workspace(Path::new(env!("CARGO_MANIFEST_DIR")))
    .context("this example runs inside the thought-embeddings workspace")?;

  Ok(root.join(relative))
}
