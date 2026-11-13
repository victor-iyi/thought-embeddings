//! `the store status` and `the store ls`: the counts, each on its own line, and every artifact with its size.

use std::fs;

use the::store::{Artifact, Key, Store};

use crate::common::{text, the};
use crate::{TestResult, age, manifest, publish, the_json};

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
