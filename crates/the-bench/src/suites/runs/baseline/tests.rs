//! The counts of the run rows, each derived from the calls the code makes.

use super::*;
use crate::suites::probe::counted;
use crate::suites::runs::runs;
use crate::testing::TestResult;

#[test]
fn a_chain_walk_costs_the_tier_calls_the_code_makes() -> TestResult {
  let ops = counted(runs, "chain/walk")?;

  // For S segments the walk fetches each segment and the run's record (S + 1 fetches) and asks `has` before each fetch
  // and again for each link it follows (2 S + 2). Of its S + 2 manifest reads, the S + 1 probes of the chain go in
  // windows of 16 keys, one `manifests` call each, and one stays a `manifest` call: 3 S + 4 + ceil((S + 1) / 16).
  assert_eq!(
    (ops.what.as_str(), ops.count, ops.range),
    (
      "tier calls",
      3 * QUICK_SEGMENTS + 4 + (QUICK_SEGMENTS + 1).div_ceil(16),
      0
    )
  );

  Ok(())
}

#[test]
fn opening_a_reader_on_disk_reads_the_files_the_code_reads() -> TestResult {
  // A run's segments, journal and samples are read with the crate's own readers, which emit no store read event: the
  // row is saved as time only until a stage makes those reads visible.
  assert_eq!(counted(runs, "reader/open")?.count, 0);

  Ok(())
}
