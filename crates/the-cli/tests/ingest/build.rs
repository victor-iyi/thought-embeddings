//! `the ingest build`: it pins a dataset index, reports every unit, does nothing on a rerun, and refuses an empty
//! source folder.

use std::fs;

use crate::common::{text, the, the_with};
use crate::{TestResult, corpus, json};

#[test]
fn build_pins_a_dataset_index_that_status_shows_and_a_rerun_does_nothing() -> TestResult {
  let (work, source, store) = corpus(&[("resultsZAA_NR.mat", "A sentence.")])?;
  let source = source.to_str().ok_or("utf-8")?;

  let built = the(&store, &["ingest", "build", "--source", source])?;
  assert!(built.status.success(), "{}", text(&built.stderr));

  let out = text(&built.stdout);
  assert!(out.contains("1 recordings lowered now"), "{out}");
  assert!(out.contains("text.sentence"), "{out}");
  assert!(out.contains("UNVERIFIED"), "{out}");

  // THE_DATA names the root holding one folder per dataset, and the work folder holds this dataset's.
  let again = the_with(&store, &["ingest", "build"], &[("THE_DATA", work.path().as_os_str())])?;
  assert!(again.status.success(), "{}", text(&again.stderr));
  assert!(text(&again.stdout).contains("nothing to do"), "{}", text(&again.stdout));

  let status = the(&store, &["ingest", "status"])?;

  assert!(
    text(&status.stdout).contains("pinned as `dataset.zuco1`"),
    "{}",
    text(&status.stdout)
  );

  let unknown = the(&store, &["ingest", "build", "--dataset", "zuco9", "--source", source])?;
  assert!(!unknown.status.success());

  assert!(
    text(&unknown.stderr).contains("implemented: zuco1"),
    "{}",
    text(&unknown.stderr)
  );

  Ok(())
}

#[test]
fn build_refuses_a_source_folder_with_no_units() -> TestResult {
  let (work, source, store) = corpus(&[])?;
  fs::write(source.join("notes.txt"), "not a unit")?;

  let output = the(
    &store,
    &["ingest", "build", "--source", source.to_str().ok_or("utf-8")?],
  )?;

  assert!(!output.status.success(), "an empty source is not an empty dataset");

  assert!(
    text(&output.stderr).contains("no zuco1 source files"),
    "{}",
    text(&output.stderr)
  );

  let status = the(&store, &["ingest", "status"])?;

  assert!(
    text(&status.stdout).starts_with("nothing built yet"),
    "{}",
    text(&status.stdout)
  );

  drop(work);

  Ok(())
}

#[test]
fn build_json_reports_every_unit_and_a_rerun_reports_nothing_done() -> TestResult {
  let (_work, source, store) = corpus(&[("resultsZAA_NR.mat", "One."), ("resultsZAB_SR.mat", "Two.")])?;
  let source = source.to_str().ok_or("utf-8")?;

  let first = json(&the(
    &store,
    &["--json", "ingest", "build", "--source", source, "--jobs", "0"],
  )?)?;

  assert_eq!(first["dataset"], "zuco1");
  assert_eq!(first["nothing_done"], false);

  assert!(
    first.get("fetch").is_some_and(serde_json::Value::is_null),
    "no --fetch, no fetch report: {first}"
  );

  assert_eq!(
    (first["parsed"].as_u64(), first["lowered"].as_u64()),
    (Some(2), Some(2))
  );

  let names: Vec<&str> = first["units"]
    .as_array()
    .ok_or("units")?
    .iter()
    .filter_map(|u| u["name"].as_str())
    .collect();

  assert_eq!(names, ["resultsZAA_NR.mat", "resultsZAB_SR.mat"]);
  assert_eq!(first["index"]["recordings"].as_array().map(Vec::len), Some(2));

  // The fixture is far poorer than ZuCo, so the registry's expectations go unmet; each one is truly absent.
  let held = first["index"]["capabilities"].as_array().ok_or("capabilities")?;
  let unmet = first["unmet"].as_array().ok_or("unmet")?;

  assert!(
    !unmet.is_empty() && unmet.iter().all(|c| !held.contains(c)),
    "{unmet:?} against {held:?}"
  );

  let again = json(&the(&store, &["--json", "ingest", "build", "--source", source])?)?;
  assert_eq!(again["nothing_done"], true);

  assert_eq!(
    (again["parsed"].as_u64(), again["lowered"].as_u64()),
    (Some(0), Some(0))
  );

  assert_eq!(
    again["key"], first["key"],
    "the same source gives the same dataset index"
  );

  Ok(())
}
