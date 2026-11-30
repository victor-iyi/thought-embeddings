//! Tests of the view suite as a whole: which benchmarks it runs, and in what order.

use super::*;
use crate::options::Options;
use crate::run::Home;
use crate::testing::TestResult;

/// Every benchmark of the suite, in the order it runs them.
const NAMES: [&str; 36] = [
  "epochs/all/build",
  "epochs/all/hit",
  "epochs/first/build",
  "epochs/first/hit",
  "epochs/largest/build",
  "epochs/largest/hit",
  "epochs/concat/build",
  "epochs/concat/hit",
  "epochs/window/build",
  "epochs/window/hit",
  "epochs/all/read",
  "nan/build",
  "nan/hit",
  "masks/build",
  "masks/hit",
  "splits/units+loso/build",
  "splits/loso/build",
  "splits/loso/hit",
  "splits/loso-stimulus/build",
  "splits/loso-stimulus/hit",
  "splits/transfer-task/build",
  "splits/transfer-task/hit",
  "splits/enrollment/build",
  "splits/enrollment/hit",
  "frame/fold",
  "fit/zscore/build",
  "fit/euclidean/build",
  "fit/hit",
  "pack/train",
  "pack/step",
  "pack/step/euclidean",
  "resample/build",
  "band/build",
  "band/hit",
  "band/long",
  "band/long/half",
];

/// The rows that need the `fixtures` feature, which follow the others.
#[cfg(feature = "fixtures")]
const COHORT: &[&str] = &[
  "legs/serial",
  "open/narrowed",
  "fit/loso-12-folds/cold",
  "prefetch/36-recordings/slow-tier",
  "fit/loso-12-folds/cold/zscore-subject",
  "fit/loso-12-folds/cold/zscore-pool",
  "fit/loso-12-folds/cold/euclidean-pool",
  "fit/loso-12-folds/cold/zscore-pool/105-channels",
  "fit/loso-12-folds/cold/euclidean-pool/105-channels",
  "fit/euclidean/build/128-channels",
];

/// The same without the feature: none.
#[cfg(not(feature = "fixtures"))]
const COHORT: &[&str] = &[];

#[test]
fn a_quick_run_builds_and_hits_every_view_and_says_how_large_the_dataset_was() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let run = crate::run_in(&Home::in_store(store), "view", view, &Options::quick())?;

  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();

  assert_eq!(names, NAMES.iter().chain(COHORT).copied().collect::<Vec<_>>());

  assert!(
    run.report.measurements.iter().all(|m| m.throughput.is_some()),
    "every view benchmark walks items or moves bytes"
  );

  assert_eq!(run.notes.len(), 1, "{:?}", run.notes);
  assert!(run.notes[0].starts_with("view: 8 recordings"), "{:?}", run.notes);

  Ok(())
}

#[test]
fn a_filtered_run_writes_the_dataset_only_for_what_it_runs() -> TestResult {
  let (_root, store) = crate::testing::store()?;

  let options = Options {
    filters: vec!["nan/hit".to_owned()],
    ..Options::quick()
  };

  let run = crate::run_in(&Home::in_store(store), "view", view, &options)?;
  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();

  assert_eq!(names, ["nan/hit"]);
  assert_eq!(run.notes.len(), 1, "the dataset was written once, for that benchmark");

  let nothing = Options {
    filters: vec!["no-such-view".to_owned()],
    ..Options::quick()
  };

  let (_root, store) = crate::testing::store()?;
  let run = crate::run_in(&Home::in_store(store), "view", view, &nothing)?;

  assert_eq!(
    run.notes,
    Vec::<String>::new(),
    "no benchmark ran, so no dataset was written"
  );

  Ok(())
}
