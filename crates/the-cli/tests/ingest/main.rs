//! `the ingest`: build pins an unverified source and dataset, verify fails loudly unless every unit passes, a rerun
//! does nothing, probe reads a file without a store, and every folder or dataset error surfaces before any work.
//!
//! One file per action (`build`, `probe`, `status`, `verify`); this one holds what they share, and the test that
//! spans every action.

#[path = "../common/mod.rs"]
mod common;

mod build;
mod probe;
mod status;
mod verify;

use std::ffi::OsStr;
use std::fs;

use common::{TestResult, results_file, text, the, the_with};
use serde_json::Value;

/// A work folder holding `zuco1/` with one fixture unit per `(file, text)`, and the store path beside it.
fn corpus(
  units: &[(&str, &str)],
) -> Result<(tempfile::TempDir, std::path::PathBuf, std::path::PathBuf), std::io::Error> {
  let work = tempfile::tempdir()?;
  let (source, store) = (work.path().join("zuco1"), work.path().join("store"));
  fs::create_dir(&source)?;

  for (file, sentence) in units {
    fs::write(source.join(file), results_file(sentence))?;
  }

  Ok((work, source, store))
}

/// Parses stdout as JSON, naming both streams when it is not.
fn json(output: &std::process::Output) -> Result<Value, String> {
  serde_json::from_slice(&output.stdout).map_err(|error| {
    format!(
      "{error}: stdout {:?}, stderr {:?}",
      text(&output.stdout),
      text(&output.stderr)
    )
  })
}

#[test]
fn fetch_build_and_verify_refuse_an_unknown_dataset_or_a_relative_folder_before_any_work() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = work.path().join("store");
  let relative = OsStr::new("relative/folder");

  for args in [
    &["ingest", "fetch", "--dataset", "zuco9"][..],
    &["ingest", "build", "--dataset", "zuco9", "--fetch"],
    &["ingest", "verify", "--dataset", "zuco9"],
    &["ingest", "status", "--dataset", "zuco9"],
  ] {
    let output = the(&store, args)?;
    assert!(!output.status.success(), "{args:?}");

    assert!(
      text(&output.stderr).contains("implemented: zuco1"),
      "{args:?}: {}",
      text(&output.stderr)
    );
  }

  for (var, args) in [
    ("THE_DATA", &["ingest", "fetch"][..]),
    ("THE_DATA", &["ingest", "build", "--fetch"]),
    ("THE_DATA", &["ingest", "build"]),
    ("THE_PARITY", &["ingest", "verify"]),
  ] {
    let output = the_with(&store, args, &[(var, relative)])?;
    assert!(!output.status.success(), "{var} {args:?}");

    assert!(
      text(&output.stderr).contains(&format!("{var} must be an absolute path")),
      "{var} {args:?}: {}",
      text(&output.stderr)
    );
  }

  assert!(
    !work.path().join("relative").exists(),
    "nothing is created for a refused folder"
  );

  Ok(())
}
