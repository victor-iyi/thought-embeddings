//! The variables that describe a notebook session (`THE_NB_*`, `THE_STORE`, `THE_DEVICE`), read once. A kernel with
//! none of them set works in the demo workspace under the repository's `res/`.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use crate::error::{NbError, NbResult};

/// The session's working workspace: the clone, a demo root or an overlay root.
pub const WORKSPACE: &str = "THE_NB_WORKSPACE";
/// The repository workspace that holds `notebooks/`.
pub const ROOT: &str = "THE_NB_ROOT";
/// The session folder, where stage marks are written.
pub const SESSION: &str = "THE_NB_SESSION";
/// The remote tier folder, or empty for none.
pub const TIER: &str = "THE_NB_TIER";
/// The device request.
pub const DEVICE: &str = "THE_NB_DEVICE";
/// `1` when the working workspace is a demo or fixture workspace.
pub const FIXTURE: &str = "THE_NB_FIXTURE";
/// The local store.
pub const STORE: &str = "THE_STORE";
/// The device request of every `the` program, read when the session names none.
pub const SYSTEM_DEVICE: &str = "THE_DEVICE";

// The kernel's own folder: the demo workspace the Python notebooks write (`res/notebooks/demo`) keeps its store to
// itself.
/// The demo workspace's folder under the repository workspace's `res/`: the working workspace when none is named.
pub const DEMO_DIR: &str = "notebooks/rust-demo";

/// The session as the environment describes it. Every path is absolute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Env {
  /// The working workspace (`THE_NB_WORKSPACE`): holds `experiments/catalog.toml`. The demo workspace when unset.
  pub workspace: PathBuf,
  /// The repository workspace (`THE_NB_ROOT`); the working workspace when unset.
  pub root: PathBuf,
  /// The session folder (`THE_NB_SESSION`), when set.
  pub session: Option<PathBuf>,
  /// The remote tier (`THE_NB_TIER`); `None` when unset or empty.
  pub tier: Option<PathBuf>,
  /// The device request (`THE_NB_DEVICE`, else `THE_DEVICE`); `auto` when both are unset.
  pub device: String,
  /// Whether the working workspace is a demo or fixture one (`THE_NB_FIXTURE=1`, or no workspace named).
  pub fixture: bool,
  /// The local store (`THE_STORE`); `res/store` in the working workspace when unset.
  pub store: PathBuf,
}

impl Env {
  /// Reads the session from the process environment.
  ///
  /// # Errors
  ///
  /// [`NbError::Env`] when `THE_NB_WORKSPACE` is unset and this crate was built outside a repository workspace, or
  /// any path variable is relative.
  pub fn read() -> NbResult<Self> {
    Self::from_lookup(the::store::env_var)
  }

  /// Reads the session through `lookup`, which answers a variable's value by name.
  ///
  /// # Errors
  ///
  /// As [`Env::read`].
  pub fn from_lookup(lookup: impl Fn(&str) -> Option<OsString>) -> NbResult<Self> {
    Self::resolve(lookup, repository())
  }

  /// Whether the working workspace is the demo workspace this crate keeps under its repository's `res/`.
  #[must_use]
  pub fn is_demo(&self) -> bool {
    repository().is_some_and(|root| self.workspace == demo_root(root))
  }

  // Nothing prepares a kernel's environment, so nothing set must still mean something: the demo workspace, marked as
  // a fixture, with its own store.
  /// Reads the session through `lookup`; `repository` is the repository workspace, whose demo workspace is the
  /// working workspace when none is named.
  fn resolve(lookup: impl Fn(&str) -> Option<OsString>, repository: Option<&Path>) -> NbResult<Self> {
    let path = |name: &'static str| -> NbResult<Option<PathBuf>> {
      match lookup(name).filter(|value| !value.is_empty()) {
        None => Ok(None),
        Some(value) => absolute(name, PathBuf::from(value)).map(Some),
      }
    };

    let named = path(WORKSPACE)?;
    let defaulted = named.is_none();
    let workspace = named.or_else(|| repository.map(demo_root)).ok_or(NbError::Env {
      name: WORKSPACE,
      reason: "not set, and this crate was not built inside a repository workspace: set it to a workspace holding \
                 experiments/catalog.toml"
        .to_owned(),
    })?;
    let root = path(ROOT)?.unwrap_or_else(|| workspace.clone());
    let store = path(STORE)?.unwrap_or_else(|| workspace.join(the::store::RES_DIR).join("store"));
    let device = [DEVICE, SYSTEM_DEVICE]
      .into_iter()
      .find_map(|name| lookup(name).filter(|value| !value.is_empty()))
      .map_or_else(|| "auto".to_owned(), |value| value.to_string_lossy().into_owned());
    let fixture = defaulted || lookup(FIXTURE).is_some_and(|value| value == "1");

    Ok(Self {
      session: path(SESSION)?,
      tier: path(TIER)?,
      workspace,
      root,
      device,
      fixture,
      store,
    })
  }
}

// The crate's folder is known when it is compiled, so the kernel finds its repository whatever folder a notebook is
// opened from.
/// The repository workspace that holds this crate.
fn repository() -> Option<&'static Path> {
  the::store::find_workspace(Path::new(env!("CARGO_MANIFEST_DIR")))
}

/// The demo workspace of the repository workspace `root`.
fn demo_root(root: &Path) -> PathBuf {
  root.join(the::store::RES_DIR).join(DEMO_DIR)
}

/// The absolute path the variable `name` holds; `None` when it is unset or empty.
///
/// # Errors
///
/// [`NbError::Env`] for a relative path.
pub fn path_var(name: &'static str) -> NbResult<Option<PathBuf>> {
  match the::store::env_var(name).filter(|value| !value.is_empty()) {
    None => Ok(None),
    Some(value) => absolute(name, PathBuf::from(value)).map(Some),
  }
}

/// `value` when it is absolute, else [`NbError::Env`] naming `name`.
fn absolute(name: &'static str, value: PathBuf) -> NbResult<PathBuf> {
  if Path::is_absolute(&value) {
    return Ok(value);
  }

  Err(NbError::Env {
    name,
    reason: format!("{} is relative; name an absolute path", value.display()),
  })
}

#[cfg(test)]
mod tests {
  use std::collections::BTreeMap;

  use super::*;

  /// A lookup over fixed pairs.
  fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<OsString> {
    let map: BTreeMap<String, OsString> = pairs
      .iter()
      .map(|(k, v)| ((*k).to_owned(), OsString::from(v)))
      .collect();

    move |name| map.get(name).cloned()
  }

  #[test]
  fn unset_optional_variables_take_the_session_defaults() -> NbResult<()> {
    let env = Env::from_lookup(lookup(&[(WORKSPACE, "/w"), (TIER, "")]))?;

    assert_eq!(env.root, PathBuf::from("/w"));
    assert_eq!(env.store, PathBuf::from("/w/res/store"));
    assert_eq!(env.device, "auto");
    assert_eq!(env.tier, None, "an empty tier means no tier");
    assert!(!env.fixture);

    Ok(())
  }

  #[test]
  fn with_nothing_set_the_session_is_the_repositorys_demo_workspace_marked_a_fixture() -> NbResult<()> {
    let env = Env::resolve(lookup(&[]), Some(Path::new("/r")))?;

    assert_eq!(env.workspace, PathBuf::from("/r/res/notebooks/rust-demo"));
    assert_eq!(env.store, PathBuf::from("/r/res/notebooks/rust-demo/res/store"));
    assert!(env.fixture, "demo data is never shown as a result");
    assert_eq!(env.device, "auto");

    Ok(())
  }

  #[test]
  fn the_crates_own_repository_is_found_and_its_demo_workspace_is_known_as_the_demo() -> NbResult<()> {
    let env = Env::from_lookup(lookup(&[]))?;

    assert_eq!(Some(env.workspace.clone()), repository().map(demo_root));
    assert!(env.is_demo());
    assert!(!Env::from_lookup(lookup(&[(WORKSPACE, "/w")]))?.is_demo());

    Ok(())
  }

  #[test]
  fn the_sessions_device_wins_over_the_systems_and_an_empty_one_counts_as_unset() -> NbResult<()> {
    let device =
      |pairs: &[(&str, &str)]| -> NbResult<String> { Ok(Env::resolve(lookup(pairs), Some(Path::new("/r")))?.device) };

    assert_eq!(device(&[(SYSTEM_DEVICE, "metal")])?, "metal");
    assert_eq!(device(&[(SYSTEM_DEVICE, "metal"), (DEVICE, "flex")])?, "flex");
    assert_eq!(device(&[(SYSTEM_DEVICE, "metal"), (DEVICE, "")])?, "metal");

    Ok(())
  }

  #[test]
  fn a_missing_workspace_outside_a_repository_or_a_relative_path_is_refused() {
    assert!(matches!(
      Env::resolve(lookup(&[]), None),
      Err(NbError::Env { name: WORKSPACE, .. })
    ));
    assert!(matches!(
      Env::from_lookup(lookup(&[(WORKSPACE, "/w"), (STORE, "res/store")])),
      Err(NbError::Env { name: STORE, .. })
    ));
  }
}
