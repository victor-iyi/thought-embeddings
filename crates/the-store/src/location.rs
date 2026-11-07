//! Where the store lives when nobody names it, so the same store is found from any directory on any machine.
//!
//! [`default_root`] tries, in order: `$THE_STORE` (absolute), `res/store` in the thought-embeddings checkout enclosing
//! the current directory or the running executable (found by [`find_workspace`]), and `thought-embeddings/store` in
//! the user's data directory.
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

use crate::error::{StoreError, io};

/// The environment variable that names the store's root explicitly; it must be absolute.
pub const STORE_ENV: &str = "THE_STORE";

/// A file only the thought-embeddings repository has, relative to its root; finding it locates the repository.
pub const WORKSPACE_MARKER: &str = "experiments/catalog.toml";

/// The checkout folder, relative to its root, that holds the corpus, the store and every other artifact; ignored by
/// git.
pub(crate) const RES_DIR: &str = "res";

// Order: `$THE_STORE`, else `res/store` in the thought-embeddings checkout enclosing the current directory or the running
// executable, else `thought-embeddings/store` in the user's data directory.
/// The store root to use when none is given.
///
/// An empty `$THE_STORE` counts as unset. The last fallback logs a warning, since a per-user store is not shared with
/// the checkout's.
///
/// # Errors
///
/// - [`StoreError::RelativeStoreEnv`] if `$THE_STORE` holds a relative path.
/// - [`StoreError::Io`] if the current directory cannot be read.
/// - [`StoreError::NoDefaultRoot`] if there is no checkout and no data directory.
///
/// # Examples
///
/// ```no_run
/// let root = the_store::default_root()?;
/// let store = the_store::Store::open(root)?;
/// # Ok::<(), the_store::StoreError>(())
/// ```
pub fn default_root() -> Result<PathBuf, StoreError> {
  choose_root(env::var_os(STORE_ENV), checkout_res, || {
    data_dir(cfg!(windows), cfg!(target_os = "macos"), |name| env::var_os(name))
  })
}

/// [`default_root`] with its three sources passed in, so the order can be tested without touching the process.
///
/// # Arguments
///
/// * `store_env` - the value of [`STORE_ENV`], if set.
/// * `checkout` - finds the checkout's `res/` folder; called only when `store_env` is unset or empty.
/// * `data` - finds the user's data directory; called only when there is no checkout.
fn choose_root(
  store_env: Option<OsString>,
  checkout: impl FnOnce() -> Result<Option<PathBuf>, StoreError>,
  data: impl FnOnce() -> Option<PathBuf>,
) -> Result<PathBuf, StoreError> {
  if let Some(root) = store_env.filter(|value| !value.is_empty()).map(PathBuf::from) {
    // A relative value would name a different store in every directory the variable follows the user into.
    if root.is_relative() {
      return Err(StoreError::RelativeStoreEnv(root));
    }

    return Ok(root);
  }

  if let Some(res) = checkout()? {
    return Ok(res.join("store"));
  }

  let root = data()
    .map(|dir| dir.join("thought-embeddings").join("store"))
    .ok_or(StoreError::NoDefaultRoot)?;
  // Outside a checkout this is a second store on the machine; say so, since work done here is not shared with it.
  tracing::warn!(root = %root.display(), "no thought-embeddings checkout found; using the per-user store (set THE_STORE to share one)");

  Ok(root)
}

/// The `res/` folder of the thought-embeddings checkout enclosing the current directory or the running executable.
///
/// `None` when neither is inside a checkout. The current directory is tried first, so a binary installed elsewhere
/// still finds the checkout it is run from.
///
/// # Errors
///
/// [`StoreError::Io`] if the current directory cannot be read.
pub fn checkout_res() -> Result<Option<PathBuf>, StoreError> {
  let cwd = env::current_dir().map_err(io("."))?;
  let exe = env::current_exe().ok();
  let workspace = find_workspace(&cwd).or_else(|| exe.as_deref().and_then(find_workspace));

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

// The platform conventions `dirs::data_local_dir` follows, written out so the store needs no extra dependency.
/// The user's local data directory: `%LOCALAPPDATA%` on Windows, `$HOME/Library/Application Support` on macOS, else an
/// absolute `$XDG_DATA_HOME` or `$HOME/.local/share`.
///
/// # Arguments
///
/// * `windows` - whether to follow the Windows convention.
/// * `macos` - whether to follow the macOS convention (ignored when `windows` is set).
/// * `lookup` - reads an environment variable; an empty value counts as unset.
fn data_dir(windows: bool, macos: bool, lookup: impl Fn(&str) -> Option<OsString>) -> Option<PathBuf> {
  let var = |name: &str| lookup(name).filter(|value| !value.is_empty()).map(PathBuf::from);
  if windows {
    return var("LOCALAPPDATA");
  }

  let home = var("HOME");
  if macos {
    return home.map(|home| home.join("Library").join("Application Support"));
  }

  var("XDG_DATA_HOME")
    .filter(|dir| dir.is_absolute())
    .or_else(|| home.map(|home| home.join(".local").join("share")))
}

#[cfg(test)]
mod tests {
  use super::*;

  type TestResult = Result<(), Box<dyn std::error::Error>>;

  fn vars(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
    let pairs: Vec<(String, OsString)> = pairs.iter().map(|(k, v)| ((*k).to_owned(), (*v).into())).collect();
    move |name| {
      pairs
        .iter()
        .find(|(key, _)| key == name)
        .map(|(_, value)| value.clone())
    }
  }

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

  #[test]
  fn each_platform_finds_its_own_data_directory() {
    let env = vars(&[("HOME", "/h"), ("LOCALAPPDATA", r"C:\data"), ("XDG_DATA_HOME", "/xdg")]);
    assert_eq!(data_dir(true, false, &env), Some(PathBuf::from(r"C:\data")));
    assert_eq!(
      data_dir(false, true, &env),
      Some(Path::new("/h").join("Library").join("Application Support"))
    );
    assert_eq!(data_dir(false, false, &env), Some(PathBuf::from("/xdg")));
  }

  #[test]
  fn a_relative_xdg_data_home_is_ignored_and_no_home_finds_nothing() {
    let relative = vars(&[("HOME", "/h"), ("XDG_DATA_HOME", "rel")]);
    assert_eq!(
      data_dir(false, false, relative),
      Some(Path::new("/h").join(".local").join("share"))
    );
    assert_eq!(data_dir(false, false, vars(&[])), None);
    assert_eq!(data_dir(false, true, vars(&[("HOME", "")])), None);
  }

  fn unreachable_checkout() -> Result<Option<PathBuf>, StoreError> {
    panic!("the checkout must not be consulted")
  }

  #[test]
  fn an_absolute_store_variable_wins_and_a_relative_or_empty_one_does_not() -> TestResult {
    let absolute = std::env::temp_dir().join("the-store-explicit");
    assert_eq!(
      choose_root(Some(absolute.clone().into()), unreachable_checkout, || None)?,
      absolute
    );
    assert!(matches!(
      choose_root(Some("relative/store".into()), unreachable_checkout, || None),
      Err(StoreError::RelativeStoreEnv(path)) if path == Path::new("relative/store")
    ));
    let checkout = std::env::temp_dir().join("checkout").join(RES_DIR);
    assert_eq!(
      choose_root(Some(OsString::new()), || Ok(Some(checkout.clone())), || None)?,
      checkout.join("store"),
      "an empty variable counts as unset"
    );
    Ok(())
  }

  #[test]
  fn without_a_checkout_the_data_directory_is_used_and_without_one_there_is_no_root() -> TestResult {
    let data = std::env::temp_dir().join("data");
    assert_eq!(
      choose_root(None, || Ok(None), || Some(data.clone()))?,
      data.join("thought-embeddings").join("store")
    );
    assert!(matches!(
      choose_root(None, || Ok(None), || None),
      Err(StoreError::NoDefaultRoot)
    ));
    let failing = || {
      Err(StoreError::Io {
        path: ".".into(),
        source: std::io::ErrorKind::NotFound.into(),
      })
    };
    assert!(matches!(
      choose_root(None, failing, || Some(data.clone())),
      Err(StoreError::Io { .. })
    ));
    Ok(())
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
