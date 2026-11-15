//! Tests of the default folders: what an environment variable names, what the workspace gives, and each error.

use std::path::Path;

use super::*;

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A `res` finder that must not be called.
fn unreachable_res() -> Result<Option<PathBuf>, the_store::StoreError> {
  Err(the_store::StoreError::Cancelled)
}

#[test]
fn an_absolute_variable_names_the_dataset_folder_even_if_missing_without_looking_for_a_workspace() -> TestResult {
  let named = locate(SOURCES, "some-set", true, Some("/named/data".into()), unreachable_res)?;
  assert_eq!(named, PathBuf::from("/named/data/some-set"));

  let parity = locate(
    REFERENCES,
    "some-set",
    false,
    Some("/named/parity".into()),
    unreachable_res,
  )?;

  assert_eq!(parity, PathBuf::from("/named/parity/some-set"));

  Ok(())
}

#[test]
fn a_relative_variable_is_refused_naming_the_variable_and_its_value() {
  for exists in [true, false] {
    let refused = locate(REFERENCES, "x", exists, Some("res/parity".into()), unreachable_res);

    assert!(
      matches!(&refused, Err(IngestError::RelativeEnv { var: PARITY_ENV, path }) if path == Path::new("res/parity")),
      "{refused:?}"
    );
  }
}

#[test]
fn the_workspace_folder_is_used_when_it_exists_or_when_it_need_not() -> TestResult {
  let res = tempfile::tempdir()?;
  let workspace = || Ok(Some(res.path().to_owned()));
  let folder = res.path().join("parity/some-set");

  let missing = locate(REFERENCES, "some-set", true, None, workspace);

  assert!(
    matches!(&missing, Err(IngestError::NoDefault { what: "reference digest", var: PARITY_ENV, tried: Some(dir) }) if *dir == folder),
    "{missing:?}"
  );

  assert_eq!(locate(REFERENCES, "some-set", false, None, workspace)?, folder);

  std::fs::create_dir_all(&folder)?;
  assert_eq!(locate(REFERENCES, "some-set", true, None, workspace)?, folder);

  Ok(())
}

#[test]
fn a_file_where_the_workspace_folder_should_be_is_not_a_source_folder() -> TestResult {
  let res = tempfile::tempdir()?;
  std::fs::create_dir_all(res.path().join("data"))?;
  std::fs::write(res.path().join("data/some-set"), b"not a folder")?;

  let found = locate(SOURCES, "some-set", true, None, || Ok(Some(res.path().to_owned())));
  assert!(matches!(found, Err(IngestError::NoDefault { .. })), "{found:?}");

  Ok(())
}

#[test]
fn outside_a_workspace_with_the_variable_unset_the_error_names_the_variable_and_no_folder() {
  for exists in [true, false] {
    let outside = locate(SOURCES, "some-set", exists, None, || Ok(None));

    assert!(
      matches!(
        outside,
        Err(IngestError::NoDefault {
          what: "dataset source",
          var: DATA_ENV,
          tried: None
        })
      ),
      "{outside:?}"
    );
  }
}

#[test]
fn each_public_finder_names_its_own_variable_folder_and_existence_rule() {
  // What the finders return depends on the variables; with either set, `locate`'s own tests above cover the case.
  if the_store::env_var(DATA_ENV).is_some() || the_store::env_var(PARITY_ENV).is_some() {
    return;
  }

  let id = "no-such-dataset-anywhere";

  for (found, what, var, under) in [
    (default_source(id), "dataset source", DATA_ENV, DATA_DIR),
    (default_parity(id), "reference digest", PARITY_ENV, PARITY_DIR),
  ] {
    match found {
      Err(IngestError::NoDefault {
        what: named,
        var: told,
        tried,
      }) => {
        assert_eq!((named, told), (what, var));
        assert!(tried.is_none_or(|dir| dir.ends_with(Path::new(under).join(id))));
      }
      other => panic!("a folder that does not exist must not be found: {other:?}"),
    }
  }

  // A fetch target need not exist yet: inside a workspace it is named, outside one the error says what to set.
  match source_dir(id) {
    Ok(dir) => assert!(dir.ends_with(Path::new(DATA_DIR).join(id)) && !dir.exists(), "{dir:?}"),
    Err(IngestError::NoDefault {
      var: DATA_ENV,
      tried: None,
      ..
    }) => {}
    Err(other) => panic!("expected the folder or the variable named, got {other:?}"),
  }
}

#[test]
fn a_failure_to_find_the_workspace_is_the_store_error() {
  let failed = locate(SOURCES, "some-set", true, None, unreachable_res);
  assert!(matches!(failed, Err(IngestError::Store(_))), "{failed:?}");
}
