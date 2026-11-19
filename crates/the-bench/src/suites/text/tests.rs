//! Tests of the text suite as a whole: which benchmarks it runs, in a workspace and out of one.

use super::*;
use crate::options::Options;
use crate::run::Home;
use crate::testing::TestResult;

#[test]
fn a_quick_run_tokenises_encodes_and_builds_targets_on_the_tiny_model() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let run = crate::run_in(&Home::in_store(store), "text", text, &Options::quick())?;

  let names: Vec<&str> = run.report.measurements.iter().map(|m| m.name.as_str()).collect();

  // Run from the workspace's own tests, the fixture is there.
  assert_eq!(
    names,
    ["tokenize/batch", "bert/forward", "targets/build"],
    "{:?}",
    run.notes
  );
  assert!(run.report.measurements.iter().all(|m| m.throughput.is_some()));

  Ok(())
}

#[test]
fn the_sentences_are_the_same_every_time_and_each_has_words() {
  let first = sentences(8);

  assert_eq!(first, sentences(8));
  assert!(first.iter().all(|sentence| sentence.split(' ').count() >= 5));
  assert_eq!(sentences(8)[..3], sentences(3)[..]);
}
