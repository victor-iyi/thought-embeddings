//! The counts of the tier rows, each derived from the calls the store makes.

use super::*;
use crate::suites::probe::counted;
use crate::testing::TestResult;

/// A store suite that runs only its tier rows.
fn rows(suite: &mut Suite) -> Result<(), BenchError> {
  let buffer = suite.bytes(1 << 20);

  benchmarks(suite, &buffer)
}

#[test]
fn a_remote_hit_costs_the_mount_calls_the_code_makes() -> TestResult {
  let ops = counted(rows, "tier/remote-hit")?;

  // The manifest read once, then each file of the artifact read once as it is copied.
  assert_eq!(
    (ops.what.as_str(), ops.count, ops.range),
    ("mount calls", QUICK_FILES as u64 + 1, 0)
  );

  Ok(())
}

#[test]
fn a_create_with_a_tier_costs_the_mount_calls_the_code_makes() -> TestResult {
  // The miss and the exact check read the manifest; the upload makes its staging, writes every file and the
  // manifest, makes the key's shard and renames.
  assert_eq!(counted(rows, "tier/create/")?.count, QUICK_FILES as u64 + 6);

  Ok(())
}

#[test]
fn many_creates_cost_the_tier_calls_the_code_makes() -> TestResult {
  // Three tier calls for each of the creates, one after another: the caller waits for all of them.
  assert_eq!(counted(rows, "tier/create-many/16")?.count, 3 * QUICK_MANY as u64);

  Ok(())
}

#[test]
fn many_creates_with_a_flushed_publisher_cost_the_tier_calls_of_the_plain_row() -> TestResult {
  let publisher = |suite: &mut Suite| {
    let buffer = suite.bytes(1 << 20);

    super::super::publisher::benchmarks(suite, &buffer)
  };

  let ops = counted(publisher, "publisher-on+flush")?;

  // The publisher moves the uploads off the caller's thread; it makes the same three calls per key.
  assert_eq!((ops.what.as_str(), ops.count), ("tier calls", 3 * QUICK_MANY as u64));

  Ok(())
}

#[test]
fn a_push_of_present_artifacts_costs_one_look_each() -> TestResult {
  // `Store::push` looks once for each local artifact on the tier and uploads none.
  assert_eq!(counted(rows, "tier/push")?.count, QUICK_PRESENT as u64);

  Ok(())
}

#[test]
fn opening_a_tier_costs_two_mount_calls() -> TestResult {
  // `objects/` and `claims/` are made; the root is not looked at first.
  assert_eq!(counted(rows, "tier/open")?.count, 2);

  Ok(())
}

#[test]
fn publishing_one_artifact_costs_the_mount_calls_the_code_makes() -> TestResult {
  // Two manifest reads (before and after) around the upload: staging, every file and the manifest, the key's shard,
  // one rename.
  assert_eq!(counted(rows, "tier/publish")?.count, QUICK_FILES as u64 + 6);

  Ok(())
}
