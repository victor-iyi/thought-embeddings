//! Tests of the verdict suite as a whole: which benchmarks it runs, and in what order.

use super::*;
use crate::options::Options;
use crate::run::Home;
use crate::testing::TestResult;

/// Every benchmark of the suite, in the order it runs them.
const NAMES: [&str; 22] = [
  "scoring/cross-reader/fold",
  "scoring/loso/fresh",
  "scoring/loso/shared",
  "scoring/cross-reader/all",
  "scoring/cross-reader/plain-loop",
  "scoring/cross-reader/plain-parallel",
  "scoring/kernel/ties",
  "floors/length/fold",
  "floors/position/fold",
  "floors/signature/fold",
  "floors/cache/hit",
  "stats/bootstrap/2000",
  "stats/bootstrap/paired/2000",
  "scorecard/fold",
  "bits/lower-bound/all",
  "flip/exact/16-subjects",
  "floors/fold/cold",
  "rank/model+6-floors",
  "rank/model+6-floors/one-pass",
  "npz/open/64MiB",
  "floors/loso/serial",
  "floors/loso/side-by-side",
];

#[test]
fn a_quick_run_scores_ranks_and_resamples_and_says_how_large_the_cohort_was() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let run = crate::run_in(&Home::in_store(store), "verdict", verdict, &Options::quick())?;

  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();

  assert_eq!(names, NAMES);

  assert!(
    run.report.measurements.iter().all(|m| m.throughput.is_some()),
    "every verdict benchmark counts queries, candidates, resamples or metrics"
  );

  assert_eq!(run.notes.len(), 1, "{:?}", run.notes);
  assert!(
    run.notes[0].contains("72 readings of 24 texts by 3 subjects"),
    "{}",
    run.notes[0]
  );

  Ok(())
}

#[test]
fn the_full_cohort_is_zuco_sized() {
  let shape = Shape::FULL;

  assert_eq!(shape.readings(), 8_400);
  assert_eq!((shape.subjects, shape.texts, shape.dim), (12, 700, 384));
  assert_eq!(shape.fold_queries(), 700);
}
