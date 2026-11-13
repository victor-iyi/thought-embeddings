//! `the store gc`: it only reports unless `--apply` is given, refuses to run past a torn manifest, and
//! `--staging-hours` decides what is stale.

use std::fs;

use serde_json::Value;
use the::store::Store;

use crate::common::{text, the};
use crate::{TestResult, age, manifest, publish, the_json};

#[test]
fn gc_reports_without_deleting_and_apply_removes_only_old_unpinned_artifacts() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let pinned = publish(&store, 0)?;
  let old = publish(&store, 1)?;
  let fresh = publish(&store, 2)?;
  store.pin("keep", &pinned.key())?;

  // Garbage collection spares artifacts younger than an hour; this one claims to be from 1970.
  let path = manifest(&old)?;
  let mut aged: Value = serde_json::from_slice(&fs::read(&path)?)?;
  aged["created_unix_ms"] = Value::from(0);
  fs::write(&path, serde_json::to_vec(&aged)?)?;

  let (ok, dry) = the_json(dir.path(), &["store", "gc"])?;
  assert!(ok);
  assert_eq!(dry["applied"], false);
  assert_eq!((dry["kept"].as_u64(), dry["spared"].as_u64()), (Some(1), Some(1)));
  assert_eq!(dry["unreachable"], serde_json::json!([old.key().to_hex()]));
  assert!(store.contains(&old.key()), "a dry run deletes nothing");

  let plain = the(dir.path(), &["store", "gc"])?;

  assert!(
    text(&plain.stdout).starts_with("kept 1 (and spared 1 recent or in use); would remove 1 artifacts ("),
    "{}",
    text(&plain.stdout)
  );

  let applied = the(dir.path(), &["store", "gc", "--apply"])?;
  assert!(applied.status.success(), "{}", text(&applied.stderr));

  assert!(
    text(&applied.stdout).contains("; removed 1 artifacts"),
    "{}",
    text(&applied.stdout)
  );

  assert!(!store.contains(&old.key()));
  assert!(store.contains(&pinned.key()) && store.contains(&fresh.key()));

  Ok(())
}

#[test]
fn gc_refuses_to_run_past_an_unreadable_manifest() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let torn = publish(&store, 0)?;
  let other = publish(&store, 1)?;
  fs::write(manifest(&torn)?, "{ torn")?;

  let output = the(dir.path(), &["store", "gc", "--apply"])?;
  assert!(!output.status.success(), "reachability is unknown past a torn manifest");

  assert!(
    text(&output.stderr).contains("unreadable manifest"),
    "{}",
    text(&output.stderr)
  );

  assert!(store.contains(&other.key()), "nothing was collected");

  Ok(())
}

#[test]
fn gc_staging_hours_decides_which_staging_and_quarantine_entries_are_old() -> TestResult {
  let dir = tempfile::tempdir()?;
  Store::open(dir.path())?;

  let staging = dir.path().join("tmp").join("left-behind");
  let quarantined = dir.path().join("quarantine").join("corrupt-copy");
  fs::create_dir(&staging)?;
  fs::create_dir(&quarantined)?;
  age(&staging, 2)?;
  age(&quarantined, 2)?;

  let counts = |hours: &str| -> Result<(Option<u64>, Option<u64>), Box<dyn std::error::Error>> {
    let (ok, report) = the_json(dir.path(), &["store", "gc", "--staging-hours", hours])?;
    assert!(ok, "{report}");

    Ok((report["stale_staging"].as_u64(), report["old_quarantine"].as_u64()))
  };

  assert_eq!(counts("24")?, (Some(0), Some(0)), "two hours is not old by the default");
  assert_eq!(counts("3")?, (Some(0), Some(0)));
  assert_eq!(counts("1")?, (Some(1), Some(1)), "but it is older than one hour");
  assert!(staging.exists() && quarantined.exists(), "a dry run removes nothing");

  let applied = the(dir.path(), &["store", "gc", "--apply", "--staging-hours", "1"])?;
  assert!(applied.status.success(), "{}", text(&applied.stderr));

  assert!(
    text(&applied.stdout).ends_with(", 1 stale staging, 1 old quarantined and 0 records of sources that are gone\n"),
    "{}",
    text(&applied.stdout)
  );

  assert!(!staging.exists() && !quarantined.exists());

  Ok(())
}

#[test]
fn gc_refuses_staging_hours_too_large_for_a_duration_as_a_usage_error() -> TestResult {
  let dir = tempfile::tempdir()?;
  let largest = (u64::MAX / 3600).to_string();

  let (ok, _) = the_json(dir.path(), &["store", "gc", "--staging-hours", &largest])?;
  assert!(ok, "the largest representable age is accepted");

  let output = the(dir.path(), &["store", "gc", "--staging-hours", &u64::MAX.to_string()])?;

  assert_eq!(
    output.status.code(),
    Some(2),
    "a usage error, not a crash: {}",
    text(&output.stderr)
  );

  assert!(
    text(&output.stderr).contains("--staging-hours"),
    "{}",
    text(&output.stderr)
  );

  Ok(())
}
