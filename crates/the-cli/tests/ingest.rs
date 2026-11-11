//! `the ingest`: build pins an unverified source and dataset, verify fails loudly unless every unit passes, a rerun
//! does nothing, probe reads a file without a store, and every folder or dataset error surfaces before any work.

mod common;

use std::ffi::OsStr;
use std::fs;
use std::path::Path;

use common::{results_file, text, the, the_with};
use serde_json::Value;

use the::data::zuco1::ZUCO1;
use the::ingest::Parity as _;
use the::store::{Cancel, Store};

type TestResult = Result<(), Box<dyn std::error::Error>>;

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
  let work = tempfile::tempdir()?;
  let (corpus, store) = (work.path().join("corpus"), work.path().join("store"));
  fs::create_dir(&corpus)?;
  fs::write(corpus.join("resultsZAA_NR.mat"), results_file("x"))?;

  let parsed = the(
    &store,
    &["ingest", "parse", "--source", corpus.to_str().ok_or("utf-8")?],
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
  let work = tempfile::tempdir()?;

  let (corpus, store, references) = (
    work.path().join("corpus"),
    work.path().join("store"),
    work.path().join("references"),
  );

  fs::create_dir(&corpus)?;
  fs::create_dir(&references)?;
  fs::write(corpus.join("resultsZAA_NR.mat"), results_file("x"))?;
  fs::write(corpus.join("resultsZAB_SR.mat"), results_file("yz"))?;

  let parity = references.to_str().ok_or("utf-8")?;

  // `--corpus` is the hidden old name of `--source`.
  let parsed = the(
    &store,
    &["ingest", "parse", "--corpus", corpus.to_str().ok_or("utf-8")?],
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
fn build_pins_a_dataset_index_that_status_shows_and_a_rerun_does_nothing() -> TestResult {
  let work = tempfile::tempdir()?;
  let (corpus, store) = (work.path().join("zuco1"), work.path().join("store"));
  fs::create_dir(&corpus)?;
  fs::write(corpus.join("resultsZAA_NR.mat"), results_file("A sentence."))?;

  let source = corpus.to_str().ok_or("utf-8")?;

  let built = the(&store, &["ingest", "build", "--source", source])?;
  assert!(built.status.success(), "{}", text(&built.stderr));

  let out = text(&built.stdout);
  assert!(out.contains("1 recordings lowered now"), "{out}");
  assert!(out.contains("text.sentence"), "{out}");
  assert!(out.contains("UNVERIFIED"), "{out}");

  // THE_DATA names the root holding one folder per dataset.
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
fn datasets_lists_the_registry_and_marks_what_this_store_has_built() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");
  let listed = the(&store, &["--json", "datasets", "--all"])?;

  assert!(listed.status.success(), "{}", text(&listed.stderr));

  let rows: Vec<serde_json::Value> = serde_json::from_slice(&listed.stdout)?;

  assert_eq!(
    rows.len(),
    the::data::registry::entries()?.len(),
    "every registry entry"
  );

  let zuco = rows
    .iter()
    .find(|row| row["registry"]["id"] == "zuco1")
    .ok_or("zuco1 is listed")?;

  assert_eq!(zuco["registry"]["status"], "implemented");
  assert!(zuco["built"].is_null(), "nothing is built into an empty store");

  Ok(())
}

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
fn probe_prints_the_field_tree_as_text_and_json_without_opening_a_store() -> TestResult {
  let (work, source, _) = corpus(&[("resultsZAA_NR.mat", "hello")])?;
  let file = source.join("resultsZAA_NR.mat");
  let file = file.to_str().ok_or("utf-8")?;
  let store = work.path().join("never-created");

  let plain = the(&store, &["ingest", "probe", file])?;
  assert!(plain.status.success(), "{}", text(&plain.stderr));

  let out = text(&plain.stdout);

  assert!(
    out.starts_with("MATLAB 5.0 MAT-file, written by the thought-embeddings CLI tests"),
    "{out}"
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

#[test]
fn status_and_datasets_show_the_built_dataset_with_the_same_keys() -> TestResult {
  let (_work, source, store) = corpus(&[("resultsZAA_NR.mat", "A sentence.")])?;

  let built = json(&the(
    &store,
    &["--json", "ingest", "build", "--source", source.to_str().ok_or("utf-8")?],
  )?)?;

  let status = json(&the(&store, &["--json", "ingest", "status", "--dataset", "zuco1"])?)?;
  let row = &status[0];

  assert_eq!(row["dataset"], "zuco1");
  assert_eq!(row["index"]["key"], built["key"]);
  assert_eq!(row["source"]["key"], built["source"]);
  assert_eq!(row["source"]["index"]["verified"], false);

  let plain = text(&the(&store, &["ingest", "status"])?.stdout);
  assert!(plain.contains("resultsZAA_NR.mat"), "{plain}");
  assert!(plain.contains("unchecked"), "the unit's parity: {plain}");
  assert!(plain.contains("UNVERIFIED (run `the ingest verify`)"), "{plain}");
  assert!(plain.lines().any(|line| line.starts_with("total ")), "{plain}");

  let datasets = json(&the(&store, &["--json", "datasets"])?)?;

  let zuco = datasets
    .as_array()
    .ok_or("an array")?
    .iter()
    .find(|d| d["registry"]["id"] == "zuco1")
    .ok_or("zuco1")?;

  assert_eq!(zuco["built"]["key"], built["key"]);
  assert_eq!(zuco["built"]["recordings"], 1);
  assert_eq!(zuco["built"]["verified"], false);

  let table = text(&the(&store, &["datasets"])?.stdout);
  let key = built["key"].as_str().ok_or("a key")?;

  // The fixture carries no neural samples, so no subject counts.
  assert!(
    table.contains(&format!("built {} (unverified): 1 recordings, 0 subjects;", &key[..12])),
    "{table}"
  );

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

/// A size as `the` prints it (`512 B`, `36.3 KiB`) in bytes, as the printed figure states it.
fn printed_bytes(cell: &str) -> Result<f64, Box<dyn std::error::Error>> {
  let (figure, unit) = cell.split_once(' ').ok_or("a figure and a unit")?;

  let scale = match unit {
    "B" => 1_u32,
    "KiB" => 1 << 10,
    "MiB" => 1 << 20,
    other => return Err(format!("unit {other}").into()),
  };

  Ok(figure.parse::<f64>()? * f64::from(scale))
}

#[test]
fn status_totals_every_column_over_the_units() -> TestResult {
  let (_work, source, store) = corpus(&[("resultsZAA_NR.mat", "One."), ("resultsZAB_SR.mat", "Two words.")])?;

  let built = the(
    &store,
    &["ingest", "build", "--source", source.to_str().ok_or("utf-8")?],
  )?;

  assert!(built.status.success(), "{}", text(&built.stderr));

  let status = json(&the(&store, &["--json", "ingest", "status"])?)?;
  let units = status[0]["source"]["index"]["units"].as_array().ok_or("units")?;

  assert_eq!(units.len(), 2);

  let groups: Vec<String> = units[0]["bytes"].as_object().ok_or("bytes")?.keys().cloned().collect();

  let source_total: u64 = ["resultsZAA_NR.mat", "resultsZAB_SR.mat"]
    .iter()
    .map(|name| fs::metadata(source.join(name)).map(|m| m.len()))
    .sum::<Result<_, _>>()?;

  let mut expected = vec![source_total];

  for group in &groups {
    expected.push(units.iter().filter_map(|unit| unit["bytes"][group].as_u64()).sum());
  }

  let plain = text(&the(&store, &["ingest", "status"])?.stdout);

  let total = plain
    .lines()
    .find(|line| line.starts_with("total "))
    .ok_or("a total row")?;

  // Every cell is "<figure> <unit>"; pair the words back up.
  let words: Vec<&str> = total.split_whitespace().skip(1).collect();
  let cells: Vec<String> = words.chunks(2).map(|pair| pair.join(" ")).collect();

  assert_eq!(cells.len(), expected.len(), "{total}");

  for (cell, bytes) in cells.iter().zip(&expected) {
    // A size is printed truncated to a tenth of its unit: never above the true count, less than a tenth below it.
    let printed = printed_bytes(cell)?;
    let tenth = printed_bytes(&format!("0.1 {}", cell.split_once(' ').ok_or("a unit")?.1))?;

    #[expect(clippy::cast_precision_loss, reason = "fixture sizes are far below 2^53")]
    let exact = *bytes as f64;

    assert!(
      printed <= exact && exact < printed + tenth.max(1.0),
      "{cell} for {bytes} bytes: {total}"
    );

    assert!(*bytes > 0, "the fixture fills every column");
  }

  Ok(())
}

#[test]
fn status_shows_a_dataset_whose_source_index_alone_is_pinned() -> TestResult {
  let (_work, source, store) = corpus(&[("resultsZAA_NR.mat", "One.")])?;

  let built = the(
    &store,
    &["ingest", "build", "--source", source.to_str().ok_or("utf-8")?],
  )?;

  assert!(built.status.success(), "{}", text(&built.stderr));

  Store::open(&store)?.unpin(&the::ingest::dataset_pin("zuco1"))?;

  let status = json(&the(&store, &["--json", "ingest", "status"])?)?;
  assert_eq!(status[0]["dataset"], "zuco1");
  assert!(status[0]["index"].is_null(), "the dataset index is no longer pinned");
  assert!(status[0]["source"]["key"].is_string(), "{status}");

  let plain = text(&the(&store, &["ingest", "status"])?.stdout);
  assert!(plain.starts_with("source index "), "only the source table: {plain}");
  assert!(plain.contains("resultsZAA_NR.mat"), "{plain}");

  Ok(())
}
