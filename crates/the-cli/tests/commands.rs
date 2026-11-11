//! The commands outside `ingest` and `store`: the phase placeholders, `the bench` and the `the datasets` table.

mod common;

use common::{text, the};
use serde_json::Value;
use the::CrateStatus;
use the::data::registry::{self, Status};
use the::store::Store;

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn every_placeholder_exits_2_naming_its_phase_and_crate_without_opening_a_store() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");

  let placeholders: [(&str, CrateStatus); 6] = [
    ("train", the::train::STATUS),
    ("embed", the::train::STATUS),
    ("verdict", the::verdict::STATUS),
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

#[test]
fn bench_saves_the_report_it_prints_and_pins_it_as_the_latest() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["--json", "bench", "--mib", "2", "--artifact-mib", "1"])?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  let report: Value = serde_json::from_slice(&output.stdout)?;

  assert_eq!(
    (report["buffer_mib"].as_u64(), report["artifact_mib"].as_u64()),
    (Some(2), Some(1))
  );

  assert_eq!(report["machine"]["os"], std::env::consts::OS);
  assert_eq!(report["machine"]["arch"], std::env::consts::ARCH);
  assert!(report["machine"]["logical_cores"].as_u64().is_some_and(|n| n >= 1));
  assert_eq!(report["crates"].as_array().map(Vec::len), Some(the::CRATES.len()));

  for measure in [
    "blake3_one_core_gib_s",
    "blake3_all_cores_gib_s",
    "publish_ms",
    "verify_hashed_ms",
  ] {
    assert!(
      report[measure].as_f64().is_some_and(|v| v.is_finite() && v > 0.0),
      "{measure}: {report}"
    );
  }

  let store = Store::open(dir.path())?;
  let pins = store.pins()?;

  let (_, key) = pins
    .iter()
    .find(|(name, _)| name == "bench-latest")
    .ok_or("the report is pinned")?;

  let saved = store.get(key)?.ok_or("the pinned report is in the store")?;

  assert_eq!(
    std::fs::read(saved.path("report.json")?)?,
    output.stdout.strip_suffix(b"\n").unwrap_or_default()
  );

  assert_eq!(
    store.status()?.artifacts,
    1,
    "the measured payload stays in the scratch store"
  );

  let scratch = std::fs::read_dir(dir.path().join("tmp"))?.count();
  assert_eq!(scratch, 0, "the scratch store is removed");

  // A second run is a new measurement, and the pin follows it.
  the(dir.path(), &["bench", "--mib", "1", "--artifact-mib", "1"])?;
  assert_eq!(store.status()?.artifacts, 2);

  assert_ne!(
    store
      .pins()?
      .iter()
      .find(|(name, _)| name == "bench-latest")
      .map(|(_, k)| *k),
    Some(*key)
  );

  Ok(())
}

#[test]
fn bench_text_names_where_the_report_went_and_every_crate() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["bench", "--mib", "1", "--artifact-mib", "1"])?;

  assert!(output.status.success(), "{}", text(&output.stderr));

  let out = text(&output.stdout);

  assert!(out.contains("(pinned as bench-latest)"), "{out}");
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
fn bench_refuses_an_artifact_larger_than_its_buffer_before_measuring() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["bench", "--mib", "1", "--artifact-mib", "2"])?;

  assert!(!output.status.success());

  assert!(
    text(&output.stderr).contains("--artifact-mib must not exceed --mib"),
    "{}",
    text(&output.stderr)
  );

  assert!(Store::open(dir.path())?.pins()?.is_empty(), "no report is saved");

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
fn bench_refuses_a_zero_or_unaddressable_size_as_a_usage_error_before_opening_the_store() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = dir.path().join("store");
  // 2^44 MiB is 2^64 bytes: it used to wrap to an empty buffer and panic on slicing.
  let huge = (1_u64 << 44).to_string();

  for (flag, value) in [("--mib", "0"), ("--artifact-mib", "0"), ("--mib", huge.as_str())] {
    let mut args = vec!["bench", "--mib", "1", "--artifact-mib", "1"];
    let at = args.iter().position(|arg| *arg == flag).ok_or("the flag")?;
    args[at + 1] = value;

    let output = the(&store, &args)?;

    assert_eq!(
      output.status.code(),
      Some(2),
      "{flag} {value}: {}",
      text(&output.stderr)
    );

    assert!(text(&output.stderr).contains(flag), "{}", text(&output.stderr));
  }

  assert!(!store.exists(), "nothing is measured, saved or pinned");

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
