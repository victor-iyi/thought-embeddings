//! The counts of the training rows that count.

use super::*;
use crate::suites::probe::counted;
use crate::suites::train::train;
use crate::testing::TestResult;

#[test]
fn a_matrix_prescan_costs_the_tier_calls_the_code_makes() -> TestResult {
  let ops = counted(train, "matrix/prescan/16-runs/slow-tier")?;

  // The pre-scan reads one manifest for each planned run to see its record, and one more; it trains nothing and asks
  // `has`, `fetch` and `publish` of no one.
  assert_eq!(
    (ops.what.as_str(), ops.count, ops.range),
    ("tier calls", QUICK_PRESCAN_RUNS + 1, 0)
  );

  Ok(())
}

#[test]
fn the_launcher_prescan_costs_the_tier_calls_the_code_makes() -> TestResult {
  let ops = counted(train, "matrix/prescan/16-runs/slow-tier/launcher")?;

  // The plan read from the tier (`has`, `manifest_bytes`, `fetch_hashed`), the pre-scan's one `manifests` call for
  // every run the local store lacks, and the listing's one `manifests` call after it: no `manifest` call per run.
  assert_eq!((ops.what.as_str(), ops.count, ops.range), ("tier calls", 5, 0));

  Ok(())
}
