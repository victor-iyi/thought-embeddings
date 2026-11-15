//! `the store verify`: every artifact is checked past a corrupt one, one key checks one artifact, and `--force`
//! hashes every file.

use std::fs;

use serde_json::Value;
use the::store::{Artifact, Key, Store};

use crate::common::{text, the};
use crate::{TestResult, publish, the_json};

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

  // Not hexadecimal, and too short to name an artifact safely.
  for malformed in ["not-a-key", "abc"] {
    let output = the(dir.path(), &["store", "verify", malformed])?;

    assert_eq!(output.status.code(), Some(2), "clap's usage error for {malformed}");
    assert!(text(&output.stderr).contains(malformed), "{}", text(&output.stderr));
  }

  Ok(())
}

#[test]
fn the_first_characters_of_a_key_name_its_artifact_when_no_other_key_starts_with_them() -> TestResult {
  let dir = tempfile::tempdir()?;
  let store = Store::open(dir.path())?;
  let made: Vec<Artifact> = (0..2).map(|n| publish(&store, n)).collect::<Result<_, _>>()?;
  let (first, second) = (made[0].key().to_hex(), made[1].key().to_hex());

  // As `the datasets` prints a key: its first twelve characters.
  let one = the(dir.path(), &["store", "verify", &first[..12]])?;
  assert!(one.status.success(), "{}", text(&one.stderr));
  assert_eq!(text(&one.stdout), format!("{first}  ok (stamped)\n"));

  let (ok, pinned) = the_json(dir.path(), &["store", "pin", "by-prefix", &second[..12]])?;
  assert!(ok);
  assert_eq!(pinned, serde_json::json!({ "pinned": "by-prefix", "key": second }));

  // A prefix of four characters no key of this store starts with.
  let absent = ["0000", "1111", "2222"]
    .into_iter()
    .find(|prefix| !first.starts_with(prefix) && !second.starts_with(prefix))
    .ok_or("one of three prefixes is free")?;

  let none = the(dir.path(), &["store", "verify", absent])?;

  assert_eq!(
    none.status.code(),
    Some(1),
    "an unknown prefix is an error, not a usage error"
  );

  assert!(
    text(&none.stderr).contains(&format!(
      "no artifact in the local store has a key starting with {absent}"
    )),
    "{}",
    text(&none.stderr)
  );

  assert!(none.stdout.is_empty(), "nothing was verified");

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
