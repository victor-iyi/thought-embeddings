//! Tests of the weights suite as a whole: which benchmarks it runs.

use super::*;
use crate::options::Options;
use crate::run::Home;
use crate::testing::TestResult;

#[test]
fn a_quick_run_writes_and_reads_every_format_and_hashes_the_weights() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let run = crate::run_in(&Home::in_store(store), "weights", weights, &Options::quick())?;

  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();

  assert_eq!(
    names,
    [
      "bpk/write",
      "bpk/read",
      "safetensors/write",
      "safetensors/read",
      "torch/write",
      "torch/read",
      "digest/model"
    ]
  );

  assert!(
    run.report.measurements.iter().all(|m| m.throughput.is_some()),
    "every row moves bytes"
  );

  Ok(())
}
