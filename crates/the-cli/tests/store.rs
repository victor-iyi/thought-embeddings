//! `the store`: every action end to end, as text and as JSON, on its success and failure paths.

mod common;

use std::fs;
use std::path::Path;

use common::{text, the, the_with};
use serde_json::Value;
use the::store::{Artifact, BoxError, Determinism, Key, Recipe, Store};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Publishes a one-file artifact whose recipe and content are told apart by `n`.
fn publish(store: &Store, n: u32) -> Result<Artifact, Box<dyn std::error::Error>> {
  let recipe = Recipe::new("test.cli", the::store::producer!("the-cli/test", 1)).params(&n)?;

  let (artifact, _) = store.get_or_create(&recipe, Determinism::Exact, |dir| -> Result<(), BoxError> {
    fs::write(dir.join("a.txt"), format!("artifact {n}"))?;
    Ok(())
  })?;

  Ok(artifact)
}

/// The artifact's `manifest.json`.
fn manifest(artifact: &Artifact) -> Result<std::path::PathBuf, Box<dyn std::error::Error>> {
  Ok(artifact.path("a.txt")?.with_file_name("manifest.json"))
}

/// Sets `path`'s modification time to `hours` hours ago, so garbage collection and status judge it that old.
fn age(path: &Path, hours: u64) -> Result<(), Box<dyn std::error::Error>> {
  let then = std::time::SystemTime::now() - std::time::Duration::from_hours(hours);
  fs::File::open(path)?.set_modified(then)?;

  Ok(())
}

/// Runs `the --json <args>` and parses stdout, whatever the exit status.
fn the_json(store: &Path, args: &[&str]) -> Result<(bool, Value), Box<dyn std::error::Error>> {
  let output = the(store, &[&["--json"], args].concat())?;

  let value = serde_json::from_slice(&output.stdout).map_err(|error| {
    format!(
      "{error}: stdout {:?}, stderr {:?}",
      text(&output.stdout),
      text(&output.stderr)
    )
  })?;

  Ok((output.status.success(), value))
}

#[test]
fn status_of_an_empty_store_counts_nothing_and_names_its_root() -> TestResult {
  let dir = tempfile::tempdir()?;
  let root = dir.path().join("store");

  let (ok, status) = the_json(&root, &["store", "status"])?;
  assert!(ok);
  assert_eq!(status["root"], root.to_str().ok_or("utf-8")?);

  for count in [
    "artifacts",
    "bytes",
    "unreadable",
    "pins",
    "stale_staging",
    "quarantined",
  ] {
    assert_eq!(status[count], 0, "{count}");
  }

  assert!(status["remote"].is_null());

  let plain = the(&root, &["store", "status"])?;
  let out = text(&plain.stdout);

  assert!(out.contains("artifacts     0 (0 B)"), "{out}");
  assert!(out.contains("remote        none"), "{out}");

  Ok(())
}

#[test]
fn ls_lists_every_artifact_with_its_size_and_kind() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;

  let keys: Vec<Key> = (0..2)
    .map(|n| publish(&store, n).map(|a| a.key()))
    .collect::<Result<_, _>>()?;

  let listed = the(dir.path(), &["store", "ls"])?;
  assert!(listed.status.success(), "{}", text(&listed.stderr));

  let out = text(&listed.stdout);
  assert_eq!(out.lines().count(), 2, "{out}");

  for key in &keys {
    let line = out
      .lines()
      .find(|line| line.starts_with(&key.to_hex()))
      .ok_or("every key is listed")?;

    assert!(line.ends_with("test.cli") && line.contains(" B "), "{line}");
  }

  let (_, manifests) = the_json(dir.path(), &["store", "ls"])?;

  let mut listed: Vec<String> = manifests
    .as_array()
    .ok_or("an array")?
    .iter()
    .filter_map(|m| m["key"].as_str().map(str::to_owned))
    .collect();

  listed.sort();

  let mut expected: Vec<String> = keys.iter().map(Key::to_hex).collect();
  expected.sort();

  assert_eq!(listed, expected);

  Ok(())
}

#[test]
fn ls_warns_about_an_unreadable_manifest_without_failing() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let torn = publish(&store, 0)?;
  publish(&store, 1)?;
  fs::write(manifest(&torn)?, "{ torn")?;

  let listed = the(dir.path(), &["store", "ls"])?;
  assert!(listed.status.success());

  assert_eq!(
    text(&listed.stdout).lines().count(),
    1,
    "only the readable artifact is listed"
  );

  assert!(
    text(&listed.stderr).contains("1 artifacts have an unreadable manifest"),
    "{}",
    text(&listed.stderr)
  );

  Ok(())
}

#[test]
fn verify_fails_after_checking_every_artifact_and_quarantines_the_corrupt_one() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let made: Vec<Artifact> = (0..3).map(|n| publish(&store, n)).collect::<Result<_, _>>()?;
  fs::write(made[1].path("a.txt")?, "tampered")?;

  let output = the(dir.path(), &["--json", "store", "verify", "--force"])?;
  assert!(!output.status.success(), "a corrupt artifact fails the run");

  assert!(
    text(&output.stderr).contains("1 of 3 artifacts failed verification"),
    "{}",
    text(&output.stderr)
  );

  let rows: Vec<Value> = serde_json::from_slice(&output.stdout)?;
  assert_eq!(rows.len(), 3, "the artifacts after the corrupt one are still checked");

  for row in &rows {
    let corrupt = row["key"] == made[1].key().to_hex();
    assert_eq!(row["status"], if corrupt { "corrupt" } else { "ok" }, "{row}");
    assert_eq!(row["error"].is_null(), !corrupt, "{row}");
    assert_eq!(row["verification"].is_null(), corrupt, "{row}");
  }

  let (_, status) = the_json(dir.path(), &["store", "status"])?;

  assert_eq!(
    (status["artifacts"].as_u64(), status["quarantined"].as_u64()),
    (Some(2), Some(1))
  );

  let again = the(dir.path(), &["store", "verify"])?;
  assert!(again.status.success(), "the corrupt artifact left with the quarantine");

  assert_eq!(
    text(&again.stdout).matches("  ok (").count(),
    2,
    "{}",
    text(&again.stdout)
  );

  Ok(())
}

#[test]
fn verify_of_one_key_checks_that_artifact_alone_and_fails_on_an_unknown_one() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let healthy = publish(&store, 0)?;
  let corrupt = publish(&store, 1)?;
  fs::write(corrupt.path("a.txt")?, "tampered")?;

  let one = the(dir.path(), &["store", "verify", &healthy.key().to_hex()])?;
  assert!(one.status.success(), "{}", text(&one.stdout));

  assert_eq!(
    text(&one.stdout).lines().count(),
    1,
    "only the named artifact is checked"
  );

  assert!(text(&one.stdout).starts_with(&format!("{}  ok (", healthy.key())));

  let unknown = "ab".repeat(32).parse::<Key>()?;
  let missing = the(dir.path(), &["store", "verify", &unknown.to_hex()])?;

  assert!(!missing.status.success(), "an unknown key never verifies");

  assert!(
    text(&missing.stdout).starts_with(&format!("{unknown}  error: ")),
    "{}",
    text(&missing.stdout)
  );

  assert!(
    store.contains(&corrupt.key()),
    "an artifact that was not named is left alone"
  );

  Ok(())
}

#[test]
fn a_malformed_key_is_refused_by_the_parser() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["store", "verify", "not-a-key"])?;

  assert_eq!(output.status.code(), Some(2), "clap's usage error");
  assert!(text(&output.stderr).contains("not-a-key"), "{}", text(&output.stderr));

  Ok(())
}

#[test]
fn pins_round_trip_through_pin_pins_and_unpin() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let key = publish(&store, 0)?.key().to_hex();

  let (ok, pinned) = the_json(dir.path(), &["store", "pin", "first.v1", &key])?;
  assert!(ok);
  assert_eq!(pinned, serde_json::json!({ "pinned": "first.v1", "key": key }));

  let (_, pins) = the_json(dir.path(), &["store", "pins"])?;
  assert_eq!(pins, serde_json::json!({ "first.v1": key }));

  let plain = the(dir.path(), &["store", "pins"])?;
  assert_eq!(text(&plain.stdout), format!("first.v1  {key}\n"));

  let (ok, unpinned) = the_json(dir.path(), &["store", "unpin", "first.v1"])?;
  assert!(ok);
  assert_eq!(unpinned, serde_json::json!({ "unpinned": "first.v1" }));

  let (_, pins) = the_json(dir.path(), &["store", "pins"])?;
  assert_eq!(pins, serde_json::json!({}));

  Ok(())
}

#[test]
fn pin_refuses_a_key_the_store_lacks_and_a_name_with_a_separator() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let key = publish(&store, 0)?.key().to_hex();

  let absent = the(dir.path(), &["store", "pin", "name", &"cd".repeat(32)])?;
  assert!(!absent.status.success());
  assert!(text(&absent.stderr).contains("no artifact"), "{}", text(&absent.stderr));

  let bad = the(dir.path(), &["store", "pin", "../escape", &key])?;
  assert!(!bad.status.success(), "a pin name must not leave the pins folder");
  assert!(store.pins()?.is_empty(), "nothing was pinned");

  Ok(())
}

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
fn push_uploads_only_what_the_remote_lacks() -> TestResult {
  let dir = tempfile::tempdir()?;
  let (root, remote) = (dir.path().join("store"), dir.path().join("remote"));
  fs::create_dir(&remote)?;

  let store = Store::open(&root)?;
  publish(&store, 0)?;
  publish(&store, 1)?;

  let remote_args = ["--remote", remote.to_str().ok_or("utf-8")?];

  let (ok, first) = the_json(&root, &[&remote_args[..], &["store", "push"]].concat())?;
  assert!(ok);
  assert_eq!(first, serde_json::json!({ "uploaded": 2 }));

  let again = the(&root, &[&remote_args[..], &["store", "push"]].concat())?;

  assert_eq!(
    text(&again.stdout),
    "uploaded 0 artifacts\n",
    "the remote already holds both"
  );

  // The environment variable names the same tier as the flag.
  let output = the_with(&root, &["store", "push"], &[("THE_STORE_REMOTE", remote.as_os_str())])?;
  assert!(output.status.success(), "{}", text(&output.stderr));
  assert_eq!(text(&output.stdout), "uploaded 0 artifacts\n");

  Ok(())
}

#[test]
fn push_without_a_remote_tier_is_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  let output = the(dir.path(), &["store", "push"])?;

  assert!(!output.status.success(), "pushing nowhere must not read as success");

  assert!(
    text(&output.stderr).contains("THE_STORE_REMOTE"),
    "{}",
    text(&output.stderr)
  );

  Ok(())
}

#[test]
fn status_text_puts_each_count_on_its_own_labelled_line() -> TestResult {
  let dir = tempfile::tempdir()?;
  let (root, remote) = (dir.path().join("store"), dir.path().join("remote"));
  fs::create_dir(&remote)?;

  let store = Store::open(&root)?;
  let made: Vec<Artifact> = (0..8).map(|n| publish(&store, n)).collect::<Result<_, _>>()?;
  // Every count differs, so a value printed on the wrong line shows: 5 artifacts (10 B each), 2 unreadable, 3 pins,
  // 4 stale staging entries and 1 quarantined.
  fs::write(made[0].path("a.txt")?, "tampered!!")?;

  assert!(
    store.verify(&made[0].key(), true).is_err(),
    "the tampered artifact is quarantined"
  );

  for torn in &made[1..3] {
    fs::write(manifest(torn)?, "{ torn")?;
  }

  for (n, pinned) in made[3..6].iter().enumerate() {
    store.pin(&format!("pin{n}"), &pinned.key())?;
  }

  for n in 0..4 {
    let staging = root.join("tmp").join(format!("left-behind-{n}"));
    fs::create_dir(&staging)?;
    age(&staging, 25)?;
  }

  let remote_args = ["--remote", remote.to_str().ok_or("utf-8")?];

  let output = the(&root, &[&remote_args[..], &["store", "status"]].concat())?;
  assert!(output.status.success(), "{}", text(&output.stderr));

  let (_, status) = the_json(&root, &[&remote_args[..], &["store", "status"]].concat())?;
  let remote_name = status["remote"].as_str().ok_or("a remote is described")?;

  let expected = [
    format!("store         {}", root.display()),
    "artifacts     5 (50 B)".to_owned(),
    "unreadable    2".to_owned(),
    "pins          3".to_owned(),
    "stale staging 4".to_owned(),
    "quarantined   1".to_owned(),
    format!("remote        {remote_name}"),
  ];

  assert_eq!(text(&output.stdout).lines().collect::<Vec<_>>(), expected);
  assert!(remote_name.contains(remote.to_str().ok_or("utf-8")?), "{remote_name}");

  Ok(())
}

#[test]
fn verify_trusts_stamps_by_default_and_force_hashes_every_file() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;

  for n in 0..2 {
    publish(&store, n)?;
  }

  let how = |args: &[&str]| -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let (ok, rows) = the_json(dir.path(), args)?;
    assert!(ok, "{rows}");

    Ok(
      rows
        .as_array()
        .ok_or("an array")?
        .iter()
        .filter_map(|row| row["verification"].as_str().map(str::to_owned))
        .collect(),
    )
  };

  // Publishing stamps every file, so a plain verify trusts the stamps.
  assert_eq!(how(&["store", "verify"])?, ["stamped", "stamped"]);

  assert_eq!(
    how(&["store", "verify", "--force"])?,
    ["hashed", "hashed"],
    "--force hashes even though the stamps match"
  );

  let plain = the(dir.path(), &["store", "verify", "--force"])?;

  assert_eq!(
    text(&plain.stdout).matches("  ok (hashed)").count(),
    2,
    "{}",
    text(&plain.stdout)
  );

  assert_eq!(how(&["store", "verify"])?, ["stamped", "stamped"]);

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
    text(&applied.stdout).ends_with(", 1 stale staging and 1 old quarantined\n"),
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
