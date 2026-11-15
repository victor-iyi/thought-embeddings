//! `the ingest probe`: it prints one file's field tree, as text and as JSON, and never opens a store.

use std::fs;

use crate::common::{text, the};
use crate::{TestResult, corpus, json};

#[test]
fn probe_prints_the_field_tree_as_text_and_json_without_opening_a_store() -> TestResult {
  let (work, source, _) = corpus(&[("resultsZAA_NR.mat", "hello")])?;
  let file = source.join("resultsZAA_NR.mat");
  let file = file.to_str().ok_or("utf-8")?;
  let store = work.path().join("never-created");

  let plain = the(&store, &["ingest", "probe", file])?;
  assert!(plain.status.success(), "{}", text(&plain.stderr));

  let out = text(&plain.stdout);

  assert!(
    out.starts_with("MATLAB 5.0 MAT-file"),
    "the header's text comes first: {out}"
  );

  assert!(out.contains("\nsentenceData struct 1x1"), "{out}");

  let content = out
    .lines()
    .find(|line| line.trim_start().starts_with("content"))
    .ok_or("the field is listed")?;

  assert!(
    content.contains("char/miUTF8 1") && content.ends_with("dims 1x5"),
    "{content}"
  );

  let structured = json(&the(&store, &["--json", "ingest", "probe", file])?)?;

  assert_eq!(
    structured["header"].as_str(),
    out.lines().next().and_then(|line| line.split("  (").next())
  );

  assert_eq!(structured["variables"][0]["name"], "sentenceData");
  assert_eq!(structured["bytes"], fs::metadata(file)?.len());
  assert!(!store.exists(), "probe reads one file and never creates a store");

  Ok(())
}

#[test]
fn probe_refuses_a_missing_or_malformed_file() -> TestResult {
  let work = tempfile::tempdir()?;
  let store = work.path().join("store");
  let garbage = work.path().join("garbage.mat");
  fs::write(&garbage, b"not a MAT file at all")?;

  for file in [work.path().join("missing.mat"), garbage] {
    let output = the(&store, &["ingest", "probe", file.to_str().ok_or("utf-8")?])?;
    assert!(!output.status.success(), "{} was probed", file.display());

    let stderr = text(&output.stderr);
    assert!(stderr.contains(&format!("cannot probe {}", file.display())), "{stderr}");
  }

  Ok(())
}
