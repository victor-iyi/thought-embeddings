//! `the ingest verify`: it fails loudly unless every unit has a reference digest and passes, and it remembers an
//! earlier failure.

use std::fs;
use std::path::Path;

use serde_json::Value;
use the::data::zuco1::ZUCO1;
use the::ingest::Parity as _;
use the::store::{Cancel, Store};

use crate::common::{text, the};
use crate::{TestResult, corpus, json};

/// Writes each built unit's own digest into `references` as `<stem>.json`: a reference that must pass.
fn copy_own_digests(store_root: &Path, references: &Path, names: &[&str]) -> TestResult {
  let store = Store::open(store_root)?;
  let (_, index) = the::ingest::pinned_source(&store, "zuco1")?.ok_or("an index is pinned")?;

  for unit in index.units.iter().filter(|u| names.contains(&u.name.as_str())) {
    let native = store
      .get(&unit.native.ok_or("parsed")?)?
      .ok_or("the L2 artifact is in the store")?;

    let stem = unit.name.trim_end_matches(".mat");

    fs::write(
      references.join(format!("{stem}.json")),
      ZUCO1.digest(&native, &Cancel::new())?,
    )?;
  }

  Ok(())
}

#[test]
fn build_says_the_source_is_unverified_and_verify_fails_on_a_missing_or_empty_directory() -> TestResult {
  let (work, source, store) = corpus(&[("resultsZAA_NR.mat", "x")])?;

  // `parse` is an alias of `build`.
  let parsed = the(
    &store,
    &["ingest", "parse", "--source", source.to_str().ok_or("utf-8")?],
  )?;

  assert!(parsed.status.success(), "{}", text(&parsed.stderr));
  assert!(text(&parsed.stdout).contains("UNVERIFIED"), "{}", text(&parsed.stdout));

  let typo = work.path().join("no-such-dir");
  let missing = the(&store, &["ingest", "verify", "--parity", typo.to_str().ok_or("utf-8")?])?;

  assert!(
    !missing.status.success(),
    "a mistyped reference path must not read as success"
  );

  assert!(
    text(&missing.stderr).contains("not a directory"),
    "{}",
    text(&missing.stderr)
  );

  let empty = work.path().join("empty");
  fs::create_dir(&empty)?;

  let none = the(
    &store,
    &["ingest", "verify", "--parity", empty.to_str().ok_or("utf-8")?],
  )?;

  assert!(!none.status.success());

  assert!(
    text(&none.stderr).contains("no reference digest"),
    "{}",
    text(&none.stderr)
  );

  Ok(())
}

#[test]
fn verify_fails_on_a_partial_reference_set_unless_allowed_and_passes_on_a_full_one() -> TestResult {
  let (work, source, store) = corpus(&[("resultsZAA_NR.mat", "x"), ("resultsZAB_SR.mat", "yz")])?;
  let references = work.path().join("references");
  fs::create_dir(&references)?;

  let parity = references.to_str().ok_or("utf-8")?;

  // `--corpus` is the hidden old name of `--source`.
  let parsed = the(
    &store,
    &["ingest", "parse", "--corpus", source.to_str().ok_or("utf-8")?],
  )?;

  assert!(parsed.status.success(), "{}", text(&parsed.stderr));

  copy_own_digests(&store, &references, &["resultsZAA_NR.mat"])?;

  let partial = the(&store, &["ingest", "verify", "--parity", parity])?;
  assert!(!partial.status.success(), "one file has no reference");

  assert!(
    text(&partial.stderr).contains("resultsZAB_SR.mat"),
    "{}",
    text(&partial.stderr)
  );

  let allowed = the(&store, &["ingest", "verify", "--parity", parity, "--allow-missing"])?;
  assert!(allowed.status.success(), "{}", text(&allowed.stderr));

  assert!(
    text(&allowed.stdout).contains("UNVERIFIED"),
    "{}",
    text(&allowed.stdout)
  );

  copy_own_digests(&store, &references, &["resultsZAB_SR.mat"])?;

  let full = the(&store, &["ingest", "verify", "--parity", parity])?;
  assert!(full.status.success(), "{}", text(&full.stderr));

  let status = the(&store, &["ingest", "status"])?;
  assert!(text(&status.stdout).contains(", verified"), "{}", text(&status.stdout));

  Ok(())
}

#[test]
fn verify_fails_on_a_mismatched_digest_and_remembers_the_failure_when_not_rechecked() -> TestResult {
  let (work, source, store) = corpus(&[("resultsZAA_NR.mat", "One."), ("resultsZAB_SR.mat", "Two.")])?;
  let references = work.path().join("references");
  fs::create_dir(&references)?;

  let built = the(
    &store,
    &["ingest", "build", "--source", source.to_str().ok_or("utf-8")?],
  )?;

  assert!(built.status.success(), "{}", text(&built.stderr));

  copy_own_digests(&store, &references, &["resultsZAA_NR.mat", "resultsZAB_SR.mat"])?;

  // A pattern only the reference has: one mismatch.
  let path = references.join("resultsZAB_SR.json");
  let mut digest: serde_json::Map<String, Value> = serde_json::from_slice(&fs::read(&path)?)?;
  let first = digest.values().next().cloned().ok_or("a pattern")?;
  digest.insert("sentenceData.invented".to_owned(), first);
  fs::write(&path, serde_json::to_vec(&digest)?)?;

  let parity = references.to_str().ok_or("utf-8")?;

  let failed = the(&store, &["--json", "ingest", "verify", "--parity", parity])?;
  assert!(!failed.status.success(), "one unit fails");

  let report = json(&failed)?;

  assert_eq!(
    (report["checked"].as_u64(), report["failed"].as_u64()),
    (Some(2), Some(1))
  );

  assert_eq!(report["verified"], false);

  let plain = text(&the(&store, &["ingest", "verify", "--parity", parity])?.stdout);

  let line = plain
    .lines()
    .find(|l| l.starts_with("resultsZAB_SR.mat"))
    .ok_or("the unit is listed")?;

  assert!(line.contains("FAIL (1 of "), "{plain}");

  assert!(
    plain.contains("    the comparison: ") && plain.contains("parity.json"),
    "{plain}"
  );

  assert!(plain.contains("1 of 2 checked units pass"), "{plain}");

  // Without its reference, the failed unit is not rechecked; its failure is carried, not forgiven.
  fs::remove_file(&path)?;

  let partial = the(
    &store,
    &["--json", "ingest", "verify", "--parity", parity, "--allow-missing"],
  )?;

  assert!(!partial.status.success(), "an earlier failure still fails the run");

  assert_eq!(
    json(&partial)?["carried_failures"],
    serde_json::json!(["resultsZAB_SR.mat"])
  );

  let plain = text(&the(&store, &["ingest", "verify", "--parity", parity, "--allow-missing"])?.stdout);

  assert!(
    plain.contains("resultsZAB_SR.mat        no reference digest"),
    "{plain}"
  );

  assert!(
    plain.contains("failed earlier and not rechecked (no reference here): resultsZAB_SR.mat"),
    "{plain}"
  );

  Ok(())
}
