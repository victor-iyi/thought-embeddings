//! Where the store lives when nobody names it, so the same store is found from any directory on any machine.
//!
//! [`default_root`] tries, in order: `$THE_STORE` (absolute), then `res/store` in the thought-embeddings workspace
//! enclosing the current directory, the running executable or a registered [`anchor`] (found by [`find_workspace`]).
//! There is no fallback outside a workspace: every artifact lives under the workspace's `res/`, or where `THE_STORE`
//! says.

use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::error::{StoreError, io};

/// The environment variable that names the store's root explicitly; it must be absolute.
pub const STORE_ENV: &str = "THE_STORE";

/// A file only a thought-embeddings workspace has, relative to its root; finding it locates the workspace.
pub const WORKSPACE_MARKER: &str = "experiments/catalog.toml";

/// The folder, relative to the workspace root, that holds the corpus, the store and every other artifact; ignored by
/// git.
pub const RES_DIR: &str = "res";

/// A path inside the workspace that the host registered with [`anchor`], tried after the current directory and the
/// executable.
static ANCHOR: OnceLock<PathBuf> = OnceLock::new();

// Order: `$THE_STORE`, else `res/store` in the thought-embeddings workspace enclosing the current directory, the
// running executable or the registered anchor. Outside a workspace there is deliberately no per-user fallback: the
// owner's rule is that every artifact defaults to the workspace's `res/`, so a store nobody asked for is refused.
/// The store root to use when none is given.
///
/// It is `$THE_STORE` when that is set, else `res/store` in the workspace that encloses the current directory, the
/// running executable or the registered [`anchor`]. An empty `$THE_STORE` counts as unset. Outside a workspace there
/// is no default: name a root, or set `THE_STORE`.
///
/// # Errors
///
/// - [`StoreError::RelativeStoreEnv`] if `$THE_STORE` holds a relative path.
/// - [`StoreError::Io`] if the current directory cannot be read.
/// - [`StoreError::NoDefaultRoot`] if `$THE_STORE` is unset and no workspace encloses the current directory, the
///   executable or the anchor.
///
/// # Examples
///
/// ```no_run
/// let root = the_store::default_root()?;
/// let store = the_store::Store::open(root)?;
/// # Ok::<(), the_store::StoreError>(())
/// ```
pub fn default_root() -> Result<PathBuf, StoreError> {
  choose_root(crate::env_var(STORE_ENV), workspace_res)
}

/// [`default_root`] with its two sources passed in, so the order can be tested without touching the process.
///
/// `store_env` is the value of [`STORE_ENV`], if set and not empty. `workspace` finds the workspace's `res/` folder;
/// it is called only when `store_env` is `None`.
fn choose_root(
  store_env: Option<OsString>,
  workspace: impl FnOnce() -> Result<Option<PathBuf>, StoreError>,
) -> Result<PathBuf, StoreError> {
  if let Some(root) = store_env.map(PathBuf::from) {
    // A relative value would name a different store in every directory the variable follows the user into.
    if root.is_relative() {
      return Err(StoreError::RelativeStoreEnv(root));
    }

    return Ok(root);
  }

  workspace()?
    .map(|res| res.join("store"))
    .ok_or(StoreError::NoDefaultRoot)
}

/// Registers a path inside the workspace as a third place [`workspace_res`] searches from.
///
/// A host passes one of its own files (the Python extension module, say). A library loaded into another program
/// cannot rely on the current directory or the executable: Python's executable is the interpreter, which may
/// resolve outside the workspace. The first registration wins. Later ones are ignored, so a host cannot be
/// redirected after the fact.
///
/// # Examples
///
/// ```
/// the_store::anchor(std::path::Path::new(env!("CARGO_MANIFEST_DIR")));
/// assert!(the_store::workspace_res()?.is_some(), "the crate's own folder is inside the workspace");
/// # Ok::<(), the_store::StoreError>(())
/// ```
pub fn anchor(path: &Path) {
  let _ = ANCHOR.set(path.to_path_buf());
}

/// The `res/` folder of the thought-embeddings workspace, where every artifact lives.
///
/// The workspace is the one that encloses the current directory, the running executable or the registered
/// [`anchor`], tried in that order. `None` when none of them is inside a workspace. The current directory is tried
/// first, so a binary installed elsewhere still finds the workspace it is run from.
///
/// # Errors
///
/// [`StoreError::Io`] if the current directory cannot be read.
///
/// # Examples
///
/// Scratch space for a tool or an example belongs under `res/tmp`:
///
/// ```no_run
/// let res = the_store::workspace_res()?.ok_or("run inside the workspace")?;
/// let scratch = res.join("tmp");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn workspace_res() -> Result<Option<PathBuf>, StoreError> {
  let cwd = env::current_dir().map_err(io("."))?;
  let exe = env::current_exe().ok();

  let workspace = find_workspace(&cwd)
    .or_else(|| exe.as_deref().and_then(find_workspace))
    .or_else(|| ANCHOR.get().and_then(|path| find_workspace(path)));

  Ok(workspace.map(|workspace| workspace.join(RES_DIR)))
}

/// The nearest directory at or above `start` that holds [`WORKSPACE_MARKER`]: the workspace root.
///
/// `start` may be a working directory, an executable's path or any file inside the workspace. The answer is a
/// prefix of `start` (so it borrows from it), or `None` when no ancestor holds the marker.
///
/// # Examples
///
/// ```
/// use the_store::{WORKSPACE_MARKER, find_workspace};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // A stand-in for the workspace: any folder that holds the marker file.
/// let workspace = tempfile::tempdir()?;
/// let marker = workspace.path().join(WORKSPACE_MARKER);
/// std::fs::create_dir_all(marker.parent().ok_or("the marker has a parent")?)?;
/// std::fs::write(&marker, "")?;
///
/// let deep = workspace.path().join("crates/the-cli/src");
/// std::fs::create_dir_all(&deep)?;
///
/// assert_eq!(find_workspace(&deep), Some(workspace.path()));
/// # Ok(())
/// # }
/// ```
#[must_use]
pub fn find_workspace(start: &Path) -> Option<&Path> {
  start.ancestors().find(|dir| dir.join(WORKSPACE_MARKER).is_file())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn the_workspace_is_found_from_any_subdirectory() -> TestResult {
    let workspace = tempfile::tempdir()?;
    let marker = workspace.path().join(WORKSPACE_MARKER);
    std::fs::create_dir_all(marker.parent().ok_or("marker has a parent")?)?;
    std::fs::write(&marker, "")?;

    let nested = workspace.path().join("crates").join("the-cli").join("src");
    std::fs::create_dir_all(&nested)?;

    assert_eq!(find_workspace(workspace.path()), Some(workspace.path()));
    assert_eq!(find_workspace(&nested), Some(workspace.path()));

    Ok(())
  }

  // Assumes the system temporary directory is not inside a thought-embeddings workspace.
  #[test]
  fn a_directory_outside_any_workspace_finds_none() -> TestResult {
    let outside = tempfile::tempdir()?;
    assert_eq!(find_workspace(outside.path()), None);

    Ok(())
  }

  fn unreachable_workspace() -> Result<Option<PathBuf>, StoreError> {
    panic!("the workspace must not be consulted")
  }

  #[test]
  fn an_absolute_store_variable_wins_and_a_relative_or_empty_one_does_not() -> TestResult {
    let absolute = std::env::temp_dir().join("the-store-explicit");

    assert_eq!(
      choose_root(Some(absolute.clone().into()), unreachable_workspace)?,
      absolute
    );

    assert!(matches!(
      choose_root(Some("relative/store".into()), unreachable_workspace),
      Err(StoreError::RelativeStoreEnv(path)) if path == Path::new("relative/store")
    ));

    // `env_var` already treats an empty value as unset; one that reached this far is refused, never taken as a root.
    assert!(matches!(
      choose_root(Some(OsString::new()), unreachable_workspace),
      Err(StoreError::RelativeStoreEnv(path)) if path.as_os_str().is_empty()
    ));

    Ok(())
  }

  #[test]
  fn without_a_workspace_there_is_no_default_root_rather_than_a_store_outside_res() {
    assert!(matches!(choose_root(None, || Ok(None)), Err(StoreError::NoDefaultRoot)));

    let failing = || {
      Err(StoreError::Io {
        path: ".".into(),
        source: std::io::ErrorKind::NotFound.into(),
      })
    };

    assert!(matches!(choose_root(None, failing), Err(StoreError::Io { .. })));
  }

  // The tests run with the crate directory as the working directory, which is inside this workspace.
  #[test]
  fn the_workspace_running_these_tests_is_found() -> TestResult {
    let res = workspace_res()?.ok_or("no workspace found from the crate directory")?;
    assert!(res.ends_with(RES_DIR));

    let root = res.parent().ok_or("res has a parent")?;
    assert!(root.join(WORKSPACE_MARKER).is_file());
    assert_eq!(find_workspace(Path::new(env!("CARGO_MANIFEST_DIR"))), Some(root));

    Ok(())
  }
}
