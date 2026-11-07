//! Where the store lives when nobody names it, so the same store is found from any directory on any machine.

use std::env;
use std::path::{Path, PathBuf};

use crate::error::{StoreError, io};

/// The environment variable that names the store's root explicitly; it must be absolute.
pub const STORE_ENV: &str = "ZTE_STORE";

/// A file only the zte-rs repository has, relative to its root; finding it locates the repository.
pub const WORKSPACE_MARKER: &str = "experiments/catalog.toml";

/// The checkout folder that holds the corpus, the store and every other artifact; ignored by git.
pub(crate) const RES_DIR: &str = "res";

// Order: `$ZTE_STORE`, else `res/store` in the zte-rs checkout enclosing the current directory or the running
// executable, else `zte-rs/store` in the user's data directory.
/// The store root to use when none is given.
///
/// # Errors
///
/// `$ZTE_STORE` is relative, the current directory is unreadable, or there is no checkout and no data directory.
pub fn default_root() -> Result<PathBuf, StoreError> {
  if let Some(root) = env::var_os(STORE_ENV)
    .filter(|value| !value.is_empty())
    .map(PathBuf::from)
  {
    // A relative value would name a different store in every directory the variable follows the user into.
    if root.is_relative() {
      return Err(StoreError::RelativeStoreEnv(root));
    }

    return Ok(root);
  }

  if let Some(res) = checkout_res()? {
    return Ok(res.join("store"));
  }

  let root = data_dir(cfg!(windows), cfg!(target_os = "macos"), |name| env::var_os(name))
    .map(|dir| dir.join("zte-rs").join("store"))
    .ok_or(StoreError::NoDefaultRoot)?;
  // Outside a checkout this is a second store on the machine; say so, since work done here is not shared with it.
  tracing::warn!(root = %root.display(), "no zte-rs checkout found; using the per-user store (set ZTE_STORE to share one)");

  Ok(root)
}

/// The `res/` folder of the zte-rs checkout enclosing the current directory or the running executable.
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
#[must_use]
pub fn find_workspace(start: &Path) -> Option<&Path> {
  start.ancestors().find(|dir| dir.join(WORKSPACE_MARKER).is_file())
}

// The platform conventions `dirs::data_local_dir` follows, written out so the store needs no extra dependency.
fn data_dir(windows: bool, macos: bool, lookup: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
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
  use std::ffi::OsString;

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
    let nested = workspace.path().join("crates").join("zte-cli").join("src");
    std::fs::create_dir_all(&nested)?;

    assert_eq!(find_workspace(workspace.path()), Some(workspace.path()));
    assert_eq!(find_workspace(&nested), Some(workspace.path()));
    Ok(())
  }

  // Assumes the system temporary directory is not inside a zte-rs checkout.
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
}
