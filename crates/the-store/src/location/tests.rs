//! Tests of where the workspace, its `res/` folder, the store and the scratch folder are found.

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

#[test]
fn scratch_is_the_workspace_res_tmp_folder_and_exists_after_the_call() -> TestResult {
  let res = workspace_res()?.ok_or("no workspace found from the crate directory")?;
  let tmp = scratch_root()?;

  assert_eq!(tmp, res.join("tmp"));
  assert!(tmp.is_dir());

  Ok(())
}

#[test]
fn without_a_workspace_there_is_no_scratch_rather_than_a_folder_outside_res() {
  assert!(matches!(scratch_in(None), Err(StoreError::NoWorkspace)));
}
