//! The commands outside `ingest` and `store`: the phase placeholders, `the bench` and the `the datasets` table.
//!
//! `embed` is no placeholder any more: its tests, with those of the other trees, are in `weights.rs`.

mod common;

use common::{SMALL_BENCH, TestResult, text, the};
use serde_json::Value;
use the::CrateStatus;
use the::data::registry::{self, Status};
use the::store::{Key, Store};

#[test]
fn every_placeholder_exits_2_naming_its_phase_and_crate_without_opening_a_store() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");

  let placeholders: [(&str, CrateStatus); 3] = [
    ("transfer", the::train::STATUS),
    ("decode", the::telepath::STATUS),
    ("lens", the::lens::STATUS),
  ];

  for (command, status) in placeholders {
    let output = the(&store, &[command])?;
    assert_eq!(output.status.code(), Some(2), "{command}");

    let stderr = text(&output.stderr);

    assert!(
      stderr.contains(&format!(
        "`the {command}` is not built yet: it arrives in phase {} with {}",
        status.phase, status.name
      )),
      "{stderr}"
    );

    assert!(output.stdout.is_empty(), "{command} prints nothing on stdout");
  }

  assert!(!store.exists(), "a placeholder never creates a store");

  Ok(())
}

/// The artifact the pin `name` holds in `store`, if it is set.
fn pinned(store: &Store, name: &str) -> Result<Option<Key>, Box<dyn std::error::Error>> {
  Ok(
    store
      .pins()?
      .into_iter()
      .find(|(pin, _)| pin == name)
      .map(|(_, key)| key),
  )
}

#[test]
fn bench_saves_the_report_it_prints_and_pins_it_as_the_latest() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &[&["--json"], &SMALL_BENCH[..]].concat())?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  let document: Value = serde_json::from_slice(&output.stdout)?;
  let runs = document["runs"].as_array().ok_or("the runs")?;
  assert_eq!(runs.len(), 1, "one suite was asked for");

  let run = &runs[0];
  assert_eq!(run["suite"], "store");
  assert_eq!(run["machine"]["os"], std::env::consts::OS);
  assert_eq!(run["machine"]["arch"], std::env::consts::ARCH);
  assert!(run["machine"]["logical_cores"].as_u64().is_some_and(|n| n >= 1));
  assert_eq!(document["crates"].as_array().map(Vec::len), Some(the::CRATES.len()));

  let measured = run["measurements"].as_array().ok_or("the measurements")?;
  assert_eq!(measured.len(), 1, "the filter kept one benchmark: {measured:?}");
  assert_eq!(measured[0]["name"], "recipe/key/small");
  assert!(measured[0]["time"]["median_ns"].as_f64().is_some_and(|ns| ns > 0.0));

  // The binary installs the counting allocator, so the heap columns hold figures; without it they are null.
  assert!(
    measured[0]["heap"]["allocations"]
      .as_u64()
      .is_some_and(|count| count > 0),
    "{}",
    measured[0]
  );

  let store = Store::open(dir.path())?;
  let key = pinned(&store, "bench-latest")?.ok_or("the report is pinned")?;
  let saved = store.get(&key)?.ok_or("the pinned report is in the store")?;
  let report: Value = serde_json::from_slice(&std::fs::read(saved.path("report.json")?)?)?;

  assert_eq!(run["record"]["saved"]["key"], key.to_hex());
  assert_eq!(report["measurements"], run["measurements"]);
  assert_eq!(report["suite"], "store");
  assert_eq!(store.status()?.artifacts, 1, "the benchmark's own files are scratch");

  let scratch = std::fs::read_dir(dir.path().join("tmp"))?
    .filter_map(Result::ok)
    .filter(|entry| entry.file_name().to_string_lossy().starts_with("bench-scratch-"))
    .count();

  assert_eq!(scratch, 0, "the scratch folder is removed");

  // A second run is a new measurement: the pin follows it, and it is compared with the first.
  let output = the(dir.path(), &[&["--json"], &SMALL_BENCH[..]].concat())?;
  let second: Value = serde_json::from_slice(&output.stdout)?;

  assert_eq!(store.status()?.artifacts, 2);
  assert_ne!(pinned(&store, "bench-latest")?, Some(key));
  assert_eq!(second["runs"][0]["compared_with"], key.to_hex());
  assert_eq!(pinned(&store, "bench-history")?, pinned(&store, "bench-latest")?);

  Ok(())
}

#[test]
fn bench_text_names_where_the_report_went_and_every_crate() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &SMALL_BENCH)?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  let out = text(&output.stdout);

  // The crate table comes first, so it never waits for a suite; the suite's table follows it.
  assert!(out.starts_with("crate "), "{out}");

  let crates = out.find(the::CRATES[0].name).ok_or("the crate table")?;
  let suite = out.find("store  machine: ").ok_or("the suite's table")?;

  assert!(crates < suite, "{out}");
  assert!(out.contains("recipe/key/small"), "{out}");
  assert!(out.contains("(pinned bench-latest)"), "{out}");
  assert!(!out.contains('\u{1b}'), "--color never prints no escape codes");

  for status in the::CRATES {
    let row = out
      .lines()
      .find(|line| line.starts_with(&format!("{:<13}", status.name)))
      .ok_or(status.name)?;

    assert!(row.contains(if status.built { "built" } else { "not built" }), "{row}");
  }

  Ok(())
}

#[test]
fn a_quick_or_unsaved_bench_measures_and_leaves_the_store_without_a_report() -> TestResult {
  let dir = tempfile::tempdir()?;

  for flag in ["--quick", "--no-save"] {
    let output = the(dir.path(), &[&["--json"], &SMALL_BENCH[..], &[flag]].concat())?;
    assert!(output.status.success(), "{flag}: {}", text(&output.stderr));

    let document: Value = serde_json::from_slice(&output.stdout)?;
    let run = &document["runs"][0];

    assert_eq!(run["measurements"][0]["name"], "recipe/key/small", "{flag}");
    assert!(
      run["record"]["not_saved"]["why"].is_string(),
      "{flag}: {}",
      run["record"]
    );

    // A quick run is one iteration; a run that only skips the saving is still a measurement.
    assert_eq!(
      run["measurements"][0]["time"]["samples"].as_u64() == Some(1),
      flag == "--quick",
      "{flag}"
    );
  }

  let store = Store::open(dir.path())?;
  assert!(store.pins()?.is_empty(), "no report is pinned");
  assert_eq!(store.status()?.artifacts, 0);

  Ok(())
}

#[test]
fn bench_refuses_a_suite_it_does_not_run_as_a_usage_error_before_opening_the_store() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");

  for (suite, said) in [
    ("nope", "no such suite; this build has: store"),
    ("corpus", "cargo bench -p the-bench --bench corpus -- --corpus <id>"),
  ] {
    let output = the(&store, &["bench", "--suite", suite])?;

    assert_eq!(output.status.code(), Some(2), "{suite}: {}", text(&output.stderr));
    assert!(text(&output.stderr).contains(said), "{suite}: {}", text(&output.stderr));
  }

  assert!(!store.exists(), "nothing is measured, saved or pinned");

  Ok(())
}

#[test]
fn bench_names_the_two_ways_to_run_a_fixture_suite_the_plain_binary_leaves_out() -> TestResult {
  // A binary built with the-bench's `fixtures` feature has these suites, so there is nothing to refuse. The feature
  // can come from this crate's own or from another member built in the same workspace run, so ask the library.
  // The refusal's words are checked in the binary's own unit tests whatever the features; this checks the exit status
  // and the stream, which only a binary without the feature shows.
  if the_bench::suites::ALL.iter().any(|(name, _)| *name == "feed") {
    eprintln!("skipped: this build of `the` has the-bench's fixture suites, so it refuses none");
    return Ok(());
  }

  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");

  for suite in ["feed", "train", "runs", "formats", "data"] {
    let output = the(&store, &["bench", "--suite", suite])?;
    let stderr = text(&output.stderr);

    assert_eq!(output.status.code(), Some(2), "{suite}: {stderr}");
    assert!(
      stderr.contains(&format!("cargo bench -p the-bench --bench {suite}")),
      "{suite}: {stderr}"
    );
    assert!(stderr.contains("--features fixtures"), "{suite}: {stderr}");
    assert!(stderr.contains(&format!("bench --suite {suite}")), "{suite}: {stderr}");
  }

  assert!(!store.exists(), "nothing is measured, saved or pinned");

  Ok(())
}

#[test]
fn bench_accepts_the_suites_every_build_has_beside_the_fixture_ones() -> TestResult {
  let dir = tempfile::tempdir()?;

  for suite in ["compute", "nn", "weights", "text"] {
    let output = the(dir.path(), &["bench", "--suite", suite, "--quick"])?;

    assert!(output.status.success(), "{suite}: {}", text(&output.stderr));
  }

  Ok(())
}

#[test]
fn datasets_lists_implemented_planned_and_tier_one_by_default_in_registry_order() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["datasets"])?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  let out = text(&output.stdout);
  let entries = registry::entries()?;

  let expected: Vec<&str> = entries
    .iter()
    .filter(|e| e.status != Status::Candidate || e.tier == 1)
    .map(|e| e.id.as_str())
    .collect();

  let listed: Vec<&str> = out
    .lines()
    .skip(1)
    .filter_map(|line| line.split_whitespace().next())
    .collect();

  assert!(out.starts_with("id "), "a header row: {out}");
  assert_eq!(listed, expected);

  Ok(())
}

#[test]
fn datasets_tier_shows_that_tier_alone_candidates_included() -> TestResult {
  let dir = tempfile::tempdir()?;
  let entries = registry::entries()?;

  for tier in 1..=3_u8 {
    let output = the(dir.path(), &["--json", "datasets", "--tier", &tier.to_string()])?;
    let rows: Vec<Value> = serde_json::from_slice(&output.stdout)?;
    let ids: Vec<&str> = rows.iter().filter_map(|row| row["registry"]["id"].as_str()).collect();

    let expected: Vec<&str> = entries
      .iter()
      .filter(|e| e.tier == tier)
      .map(|e| e.id.as_str())
      .collect();

    assert_eq!(ids, expected, "tier {tier}");
  }

  Ok(())
}

#[test]
fn datasets_clips_long_columns_so_the_table_stays_aligned() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["datasets", "--all"])?;
  let out = text(&output.stdout);

  for entry in registry::entries()? {
    let row = out
      .lines()
      .find(|line| line.split_whitespace().next() == Some(entry.id.as_str()))
      .ok_or("listed")?;

    let clipped: String = entry.modality.chars().take(26).collect();
    let long = entry.modality.chars().count() > 26;

    assert!(
      row.contains(&clipped) && !(long && row.contains(&entry.modality)),
      "{row}"
    );
  }

  Ok(())
}

#[test]
fn datasets_all_lists_every_registry_entry_in_order() -> TestResult {
  let dir = tempfile::tempdir()?;
  let entries = registry::entries()?;

  let output = the(dir.path(), &["--json", "datasets", "--all"])?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let rows: Vec<Value> = serde_json::from_slice(&output.stdout)?;
  let ids: Vec<&str> = rows.iter().filter_map(|row| row["registry"]["id"].as_str()).collect();
  let expected: Vec<&str> = entries.iter().map(|e| e.id.as_str()).collect();

  assert_eq!(ids, expected, "candidates beyond tier 1 included");

  let zuco = rows
    .iter()
    .find(|row| row["registry"]["id"] == "zuco1")
    .ok_or("zuco1 is listed")?;

  assert_eq!(zuco["registry"]["status"], "implemented");
  assert!(zuco["built"].is_null(), "nothing is built into an empty store");

  Ok(())
}

#[test]
fn datasets_refuses_a_tier_the_registry_does_not_use() -> TestResult {
  let dir = tempfile::tempdir()?;

  for tier in ["0", "4", "9"] {
    let output = the(dir.path(), &["datasets", "--tier", tier])?;
    assert_eq!(output.status.code(), Some(2), "tier {tier}");
    assert!(output.stdout.is_empty(), "no empty table that reads as 'no datasets'");
    assert!(text(&output.stderr).contains("--tier"), "{}", text(&output.stderr));
  }

  Ok(())
}
