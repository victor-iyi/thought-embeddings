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
/// The store and the scratch folder both live under it:
///
/// ```no_run
/// let res = the_store::workspace_res()?.ok_or("run inside the workspace")?;
/// let store = res.join("store");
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

/// The workspace's scratch folder, `res/tmp`, created if missing: where tests, tools and examples make their
/// temporary folders.
///
/// The workspace is the one [`workspace_res`] finds. Each caller makes its own folder inside, removed when dropped,
/// so scratch never lands outside `res/` and two runs never share one.
///
/// # Errors
///
/// - [`StoreError::NoWorkspace`] if no workspace encloses the current directory, the executable or the anchor.
/// - [`StoreError::Io`] if the current directory cannot be read or the folder cannot be made.
///
/// # Examples
///
/// ```
/// let scratch = tempfile::tempdir_in(the_store::scratch_root()?)?;
/// let store = the_store::Store::open(scratch.path().join("store"))?;
///
/// assert!(scratch.path().parent().is_some_and(|tmp| tmp.ends_with("res/tmp")));
/// # drop(store);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn scratch_root() -> Result<PathBuf, StoreError> {
  scratch_in(workspace_res()?)
}

/// [`scratch_root`] with the workspace's `res/` folder passed in, so the case of no workspace can be tested.
fn scratch_in(res: Option<PathBuf>) -> Result<PathBuf, StoreError> {
  let tmp = res.ok_or(StoreError::NoWorkspace)?.join("tmp");
  std::fs::create_dir_all(&tmp).map_err(io(&tmp))?;

  Ok(tmp)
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
mod tests;
