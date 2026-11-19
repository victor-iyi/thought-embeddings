//! Helpers for tests that run code from inside a thought-embeddings workspace, behind the `testing` feature.
//!
//! The facade's tests and the `the` binary's tests share them, so a scratch workspace is made one way. The demo
//! workspace ([`demo_workspace`]) is the one small workspace of synthetic data the hosts plan and train in.

mod demo;

use std::path::PathBuf;

use the_store::WORKSPACE_MARKER;

pub use demo::{DemoError, DemoWorkspace, demo_workspace};

// Assumes the system temporary directory is not inside a thought-embeddings workspace.
/// A scratch thought-embeddings workspace (just its marker file), and its canonical root.
///
/// The workspace is removed when the returned directory is dropped.
///
/// # Errors
///
/// An I/O error if the folder or the marker cannot be written.
///
/// # Examples
///
/// ```
/// let (_dir, root) = the::testing::scratch_workspace()?;
/// let inside = root.join("any").join("sub-folder");
///
/// assert_eq!(the::store::find_workspace(&inside), Some(root.as_path()));
/// # Ok::<(), std::io::Error>(())
/// ```
pub fn scratch_workspace() -> std::io::Result<(tempfile::TempDir, PathBuf)> {
  let dir = tempfile::tempdir()?;
  let root = dir.path().canonicalize()?;
  let marker = root.join(WORKSPACE_MARKER);

  std::fs::create_dir_all(marker.parent().unwrap_or(&root))?;
  std::fs::write(&marker, "")?;

  Ok((dir, root))
}
