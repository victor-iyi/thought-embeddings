//! Where the store lives when nobody names it, so the same store is found from any directory on any machine.
//!
//! [`default_root`] tries, in order: `$THE_STORE` (absolute), then `res/store` in the thought-embeddings checkout
//! enclosing the current directory, the running executable or a registered [`anchor`] (found by [`find_workspace`]).
//! There is no fallback outside a checkout: every artifact lives under the checkout's `res/`, or where `THE_STORE`
//! says.
//!
//! ```
//! use the_store::{WORKSPACE_MARKER, find_workspace};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let checkout = tempfile::tempdir()?;
//! let marker = checkout.path().join(WORKSPACE_MARKER);
//! std::fs::create_dir_all(marker.parent().ok_or("the marker has a parent")?)?;
//! std::fs::write(&marker, "")?;
//! let deep = checkout.path().join("crates/the-cli/src");
//! std::fs::create_dir_all(&deep)?;
//! assert_eq!(find_workspace(&deep), Some(checkout.path()));
//! # Ok(())
//! # }
//! ```

use std::env;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::error::{StoreError, io};

/// The environment variable that names the store's root explicitly; it must be absolute.
pub const STORE_ENV: &str = "THE_STORE";

/// A file only the thought-embeddings repository has, relative to its root; finding it locates the repository.
pub const WORKSPACE_MARKER: &str = "experiments/catalog.toml";

/// The checkout folder, relative to its root, that holds the corpus, the store and every other artifact; ignored by
/// git.
pub(crate) const RES_DIR: &str = "res";

/// A path inside the checkout that the host registered with [`anchor`], tried after the current directory and the
/// executable.
static ANCHOR: OnceLock<PathBuf> = OnceLock::new();

// Order: `$THE_STORE`, else `res/store` in the thought-embeddings checkout enclosing the current directory, the running
// executable or the registered anchor. Outside a checkout there is deliberately no per-user fallback: the owner's rule
// is that every artifact defaults to the checkout's `res/`, so a store nobody asked for is refused, not invented.
/// The store root to use when none is given.
///
/// An empty `$THE_STORE` counts as unset.
///
/// # Errors
///
/// - [`StoreError::RelativeStoreEnv`] if `$THE_STORE` holds a relative path.
/// - [`StoreError::Io`] if the current directory cannot be read.
/// - [`StoreError::NoDefaultRoot`] if `$THE_STORE` is unset and no checkout encloses the current directory, the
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
  choose_root(env::var_os(STORE_ENV), checkout_res)
}

/// [`default_root`] with its two sources passed in, so the order can be tested without touching the process.
///
/// # Arguments
///
/// * `store_env` - the value of [`STORE_ENV`], if set.
/// * `checkout` - finds the checkout's `res/` folder; called only when `store_env` is unset or empty.
fn choose_root(
  store_env: Option<OsString>,
  checkout: impl FnOnce() -> Result<Option<PathBuf>, StoreError>,
) -> Result<PathBuf, StoreError> {
  if let Some(root) = store_env.filter(|value| !value.is_empty()).map(PathBuf::from) {
    // A relative value would name a different store in every directory the variable follows the user into.
    if root.is_relative() {
      return Err(StoreError::RelativeStoreEnv(root));
    }

    return Ok(root);
  }

  checkout()?
    .map(|res| res.join("store"))
    .ok_or(StoreError::NoDefaultRoot)
}

/// Registers a path inside the checkout (a host's own file, such as the Python extension module) as a third place
/// [`checkout_res`] searches from.
///
/// Note:
///     A library loaded into another program cannot rely on the current directory or the executable: Python's
///     executable is the interpreter, which may resolve outside the checkout. The first registration wins; later
///     ones are ignored, so a host cannot be redirected after the fact.
///
/// # Examples
///
/// ```
/// the_store::anchor(std::path::Path::new(env!("CARGO_MANIFEST_DIR")));
/// assert!(the_store::checkout_res()?.is_some(), "the crate's own folder is inside the checkout");
/// # Ok::<(), the_store::StoreError>(())
/// ```
pub fn anchor(path: &Path) {
  let _ = ANCHOR.set(path.to_path_buf());
}

/// The `res/` folder of the thought-embeddings checkout enclosing the current directory, the running executable or
/// the registered [`anchor`], tried in that order.
///
/// `None` when none of them is inside a checkout. The current directory is tried first, so a binary installed
/// elsewhere still finds the checkout it is run from.
///
/// # Errors
///
/// [`StoreError::Io`] if the current directory cannot be read.
pub fn checkout_res() -> Result<Option<PathBuf>, StoreError> {
  let cwd = env::current_dir().map_err(io("."))?;
  let exe = env::current_exe().ok();
  let workspace = find_workspace(&cwd)
    .or_else(|| exe.as_deref().and_then(find_workspace))
    .or_else(|| ANCHOR.get().and_then(|path| find_workspace(path)));

  Ok(workspace.map(|workspace| workspace.join(RES_DIR)))
}

/// The nearest directory at or above `start` that holds [`WORKSPACE_MARKER`].
///
/// # Arguments
///
/// * `start` - where to begin the search: a working directory, an executable's path or a file inside the checkout.
///
/// # Returns
///
/// A prefix of `start` (so it borrows from it), or `None` when no ancestor holds the marker.
#[must_use]
pub fn find_workspace(start: &Path) -> Option<&Path> {
  start.ancestors().find(|dir| dir.join(WORKSPACE_MARKER).is_file())
}

#[cfg(test)]
mod tests {
  use super::*;

  type TestResult = Result<(), Box<dyn std::error::Error>>;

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

  // Assumes the system temporary directory is not inside a thought-embeddings checkout.
  #[test]
  fn a_directory_outside_any_workspace_finds_none() -> TestResult {
    let outside = tempfile::tempdir()?;
    assert_eq!(find_workspace(outside.path()), None);
    Ok(())
  }

  fn unreachable_checkout() -> Result<Option<PathBuf>, StoreError> {
    panic!("the checkout must not be consulted")
  }

  #[test]
  fn an_absolute_store_variable_wins_and_a_relative_or_empty_one_does_not() -> TestResult {
    let absolute = std::env::temp_dir().join("the-store-explicit");
    assert_eq!(
      choose_root(Some(absolute.clone().into()), unreachable_checkout)?,
      absolute
    );
    assert!(matches!(
      choose_root(Some("relative/store".into()), unreachable_checkout),
      Err(StoreError::RelativeStoreEnv(path)) if path == Path::new("relative/store")
    ));
    let checkout = std::env::temp_dir().join("checkout").join(RES_DIR);
    assert_eq!(
      choose_root(Some(OsString::new()), || Ok(Some(checkout.clone())))?,
      checkout.join("store"),
      "an empty variable counts as unset"
    );
    Ok(())
  }

  #[test]
  fn without_a_checkout_there_is_no_default_root_rather_than_a_store_outside_res() {
    assert!(matches!(choose_root(None, || Ok(None)), Err(StoreError::NoDefaultRoot)));
    let failing = || {
      Err(StoreError::Io {
        path: ".".into(),
        source: std::io::ErrorKind::NotFound.into(),
      })
    };
    assert!(matches!(choose_root(None, failing), Err(StoreError::Io { .. })));
  }

  // The tests run with the crate directory as the working directory, which is inside this checkout.
  #[test]
  fn the_checkout_running_these_tests_is_found() -> TestResult {
    let res = checkout_res()?.ok_or("no checkout found from the crate directory")?;
    assert!(res.ends_with(RES_DIR));
    let root = res.parent().ok_or("res has a parent")?;
    assert!(root.join(WORKSPACE_MARKER).is_file());
    assert_eq!(find_workspace(Path::new(env!("CARGO_MANIFEST_DIR"))), Some(root));
    Ok(())
  }
}
