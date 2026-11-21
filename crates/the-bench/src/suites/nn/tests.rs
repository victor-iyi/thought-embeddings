//! Tests of the nn suite as a whole: which benchmarks it runs and what it prints about the step.

use super::*;
use crate::options::Options;
use crate::run::Home;
use crate::scratch::Scratch;
use crate::suites::view::dataset::{DATASET, Readers, Shape};
use crate::testing::TestResult;

/// The stages that have weights, which run forward and backward.
const WEIGHTED: [&str; 8] = [
  "projection",
  "stem",
  "temporal-attention",
  "temporal-feed-forward",
  "temporal-stack",
  "pool",
  "word-stack",
  "head",
];

// One run for the names and the notes: the quick suite is among the slowest of this binary.
#[test]
fn a_quick_run_profiles_every_stage_runs_both_steps_and_notes_the_device_lengths_and_closed_forms() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let run = crate::run_in(&Home::in_store(store), "nn", nn, &Options::quick())?;

  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();

  let mut expected = vec!["stage/fit/forward".to_owned()];

  for stage in WEIGHTED {
    expected.push(format!("stage/{stage}/forward"));
    expected.push(format!("stage/{stage}/backward"));
  }

  expected.extend(["encoder/step", "windowed/step", "cost/closed-form"].map(str::to_owned));
  expected.extend(
    [
      "forward/uploads-per-batch",
      "forward/uploads-per-batch/unheld",
      "build/fresh",
      "build/fresh/round-trip",
      "load/held-out",
      "load/held-out/filled",
    ]
    .map(str::to_owned),
  );

  assert_eq!(names, expected);
  assert!(run.report.measurements.iter().all(|m| m.throughput.is_some()));

  for start in ["device: flex:0", "lengths: a few short windows", "step: ", "cost: "] {
    assert!(
      run.notes.iter().any(|note| note.starts_with(start)),
      "{start}: {:?}",
      run.notes
    );
  }

  Ok(())
}

#[test]
fn a_filtered_run_builds_the_step_only_for_what_it_runs() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let options = Options {
    filters: vec!["no-such-stage".to_owned()],
    ..Options::quick()
  };

  let run = crate::run_in(&Home::in_store(store), "nn", nn, &options)?;

  assert_eq!(run.notes, Vec::<String>::new(), "no benchmark ran, so no step was made");

  Ok(())
}

#[test]
fn a_built_dataset_gives_the_step_its_own_lengths() -> TestResult {
  let (root, _store) = crate::testing::store()?;
  let readers = Readers::write(&Scratch::under(Some(root.path().join("tmp"))), Shape::QUICK)?;

  let (workload, origin) = corpus_lengths(readers.store(), DATASET, &Sizes::tiny())?;
  let words: u32 = workload.readings.iter().sum();

  assert!(!workload.readings.is_empty(), "the dataset has readings");
  assert!(workload.readings.len() <= READINGS);
  assert_eq!(words as usize, workload.windows.len(), "one window for every word");
  assert!(
    workload.readings.iter().all(|&count| (1..=5).contains(&count)),
    "{:?}",
    workload.readings
  );
  assert!(
    workload.windows.iter().all(|&samples| samples > 0),
    "{:?}",
    workload.windows
  );
  assert!(origin.starts_with(DATASET), "{origin}");

  let step = Prepared::make(device::for_tests()?, Sizes::tiny(), workload.clone(), true)?;

  assert_eq!(
    step.layout.rows,
    workload.readings.len(),
    "the step is made of those readings"
  );

  // Every window is longer than one sample, so all of them are cut.
  let (cut, count) = corpus::workload(readers.store(), DATASET, READINGS, 1)?;

  assert_eq!(count, cut.windows.len());
  assert!(cut.windows.iter().all(|&samples| samples == 1));

  Ok(())
}

#[test]
fn a_dataset_the_store_does_not_hold_is_an_error() -> TestResult {
  let (_root, store) = crate::testing::store()?;

  assert!(corpus_lengths(&store, "no-such-dataset", &Sizes::tiny()).is_err());

  Ok(())
}
