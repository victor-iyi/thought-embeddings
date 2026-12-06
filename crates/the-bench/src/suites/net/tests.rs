//! The counts of the download rows, each derived from the requests the code makes.

use std::time::{Duration, Instant};

use super::*;
use crate::suites::probe::{counted, measured};
use crate::testing::TestResult;

#[test]
fn many_files_cost_the_connections_the_code_makes() -> TestResult {
  let ops = counted(net, "fetch/64x1MiB")?;

  // The test server closes a connection after one reply, and the fetch asks once for each file, so each file is one
  // connection and one request: nothing else is asked (no listing, no checksum file).
  assert_eq!(
    (ops.what.as_str(), ops.count, ops.range),
    ("connections", QUICK_FILES as u64, 0)
  );

  Ok(())
}

#[test]
fn one_large_file_costs_the_connections_the_code_makes() -> TestResult {
  // One file is one request on one connection, however large it is.
  assert_eq!(counted(net, "fetch/1x256MiB")?.count, 1);

  Ok(())
}

#[test]
fn a_resume_sends_only_the_missing_half() -> TestResult {
  // The fetch asks for the range that starts at the end of the partial file, so the host sends the second half only.
  assert_eq!(
    counted(net, "fetch/resume/half")?.count,
    (QUICK_RESUME_BYTES / 2) as u64
  );

  Ok(())
}

#[test]
fn a_fetch_with_nothing_to_do_asks_for_nothing() -> TestResult {
  // Every file is in place at its published size, and the dataset names its files, so nothing is listed or fetched.
  assert_eq!(counted(net, "fetch/nothing-to-do")?.count, 0);

  Ok(())
}

#[test]
fn the_cancel_row_returns_once_the_silent_host_lets_go() -> TestResult {
  let started = Instant::now();
  let row = measured(net, "fetch/cancel/silent-host")?;
  let margin = Duration::from_secs(5);

  assert!(
    started.elapsed() < QUICK_SILENT_HOLD + margin,
    "the cancel is seen within the hold and a margin, not after the stall timeout"
  );

  // The fetch makes its one request, the host holds it, and the cancel ends the fetch before it asks again.
  assert_eq!(row.ops.map(|ops| ops.count), Some(1));

  Ok(())
}

#[test]
fn a_hub_fetch_costs_the_connections_the_code_makes() -> TestResult {
  // Each model has four files and each file is one request on its own connection; nothing else is asked.
  assert_eq!(counted(net, "hub/fetch/3-entries")?.count, (ENTRIES * 4) as u64);

  Ok(())
}

#[test]
fn a_pin_costs_the_connections_the_code_makes() -> TestResult {
  // The revision, the tree, and the header of each shard. The fixture lists every shard with its checksum, so no file
  // is downloaded to be hashed.
  assert_eq!(counted(net, "hub/pin/8-headers")?.count, 2 + SHARDS as u64);

  Ok(())
}

#[test]
fn an_add_reads_the_files_the_code_reads() -> TestResult {
  // `add` copies each source file once, hashing it in that same pass, so a run reads the model's bytes once.
  let ops = counted(net, "hub/add/4-files")?;

  assert_eq!(
    (ops.what.as_str(), ops.count, ops.range),
    ("source bytes read", the::hub::testing::entry().source.total_bytes(), 0)
  );

  Ok(())
}
