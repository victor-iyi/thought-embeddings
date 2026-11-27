//! A fixture session whose workspace does not exist yet: the context writes the demo workspace before it opens it,
//! and refuses a store that is not the demo's own before anything is written.

use std::error::Error;
use std::ffi::OsString;
use std::path::Path;

use the_notebook::env::{self, Env};
use the_notebook::the::store::WORKSPACE_MARKER;
use the_notebook::{Context, NbError};

type TestResult = Result<(), Box<dyn Error>>;

/// The fixture session on `workspace` with the store `store`, on the CPU backend.
fn fixture_env(workspace: &Path, store: &Path) -> Result<Env, NbError> {
  let pairs = [
    (env::WORKSPACE, workspace.as_os_str().to_owned()),
    (env::STORE, store.as_os_str().to_owned()),
    (env::FIXTURE, OsString::from("1")),
    (env::DEVICE, OsString::from("flex")),
  ];

  Env::from_lookup(move |name| {
    pairs
      .iter()
      .find(|(key, _)| *key == name)
      .map(|(_, value)| value.clone())
  })
}

// One test: the compute runtime is set up once per process, under the first store that opens.
#[test]
fn a_fixture_workspace_with_no_catalogue_is_written_as_the_demo_in_its_own_store_only() -> TestResult {
  let dir = tempfile::tempdir()?;
  let workspace = dir.path().join("demo");
  let marker = workspace.join(WORKSPACE_MARKER);

  let elsewhere = Context::open_env(fixture_env(&workspace, &dir.path().join("store"))?);

  assert!(
    matches!(elsewhere, Err(NbError::Env { name: env::STORE, .. })),
    "a store that is not the demo's own is refused"
  );
  assert!(!workspace.exists(), "a refused session writes nothing");

  let own = workspace.join("res").join("store");
  let book = Context::open_env(fixture_env(&workspace, &own)?)?;

  assert!(marker.is_file(), "the demo workspace was written");
  assert!(
    book.catalog.experiment("demo").is_ok(),
    "its catalogue is the one opened"
  );
  assert_eq!(book.store.root(), own);
  assert!(book.env.fixture && !book.env.is_demo());

  Ok(())
}
