//! In resident mode the runs of one fold share one arena built once, and a run that fails or is superseded gives its arena back.

use the_store::{Cancel, Key, Store};
use the_train::error::TrainError;
use the_train::lifecycle::Outcome;
use the_train::matrix::{ArenaTally, MatrixError, work};
use the_train::testing::{HashedText, test_compute};
use the_view::testing;

use super::support::{GIVEN_BACK, TestResult, differing, first_run_ending_with, local, record_files, resident};

#[test]
fn the_runs_of_one_fold_share_one_arena_built_once_and_each_ends_as_it_does_trained_alone() -> TestResult {
  let compute = test_compute()?;
  let root = testing::tempdir()?;
  let (_, plan) = local(&root.path().join("planned"), 1, &[1, 2])?;
  let exec = resident("alone", 1).exec;

  // Each run trained on its own, in a store of its own, building its own arena.
  let mut alone = Vec::new();

  for (at, run) in plan.runs.iter().enumerate() {
    let store = Store::open(root.path().join(format!("alone-{at}")))?;
    testing::cap_readers(&store, "demo")?;

    let outcome = the_train::run(&store, &run.spec, &compute, &exec, &HashedText, None, &Cancel::new())?;

    assert!(
      matches!(&outcome, Outcome::Finished(done) if done.key() == run.key),
      "{outcome:?}"
    );
    alone.push(record_files(&store, &run.key)?);
  }

  assert!(
    alone[0].contains_key("selected/model.bpk"),
    "the selected weights are compared: {:?}",
    alone[0]
  );

  // One slot trains the seeds one after another, two start them at once: one build either way.
  for slots in [1, 2] {
    let (store, plan) = local(&root.path().join(format!("slots-{slots}")), 1, &[1, 2])?;
    let outcome = work(
      &store,
      &plan,
      &compute,
      &resident("shared", slots),
      &HashedText,
      &Cancel::new(),
    )?;

    assert_eq!(outcome.finished.len(), 2, "{slots} slot(s): {outcome:?}");
    assert_eq!(
      outcome.arenas,
      ArenaTally {
        built: 1,
        shared: 1,
        unshared: 0,
        most_held: 1
      },
      "{slots} slot(s): one arena for the fold"
    );

    for (run, alone) in plan.runs.iter().zip(&alone) {
      let shared = record_files(&store, &run.key)?;

      assert_eq!(
        differing(&shared, alone),
        Vec::<String>::new(),
        "{slots} slot(s), {}",
        run.name
      );
    }
  }

  Ok(())
}

#[test]
fn a_run_that_fails_gives_its_arena_back_so_the_next_fold_takes_its_place() -> TestResult {
  let outcome = first_run_ending_with("failing", || {
    TrainError::Matrix(MatrixError::Worker {
      device: "test".to_owned(),
      reason: "a failure the test asked for".to_owned(),
    })
  })?;

  assert_eq!((outcome.failed.len(), outcome.finished.len()), (1, 1), "{outcome:?}");
  assert_eq!(
    outcome.arenas, GIVEN_BACK,
    "the failed run's arena was given back, so the other fold's took its place in the pool of one"
  );

  Ok(())
}

#[test]
fn a_run_superseded_gives_its_arena_back_so_the_next_fold_takes_its_place() -> TestResult {
  // Another writer sealed the same segment first: the attempt ends superseded and the worker moves on.
  let outcome = first_run_ending_with("superseded", || {
    TrainError::Runs(the_runs::RunsError::Superseded {
      ordinal: 0,
      key: Key::from(blake3::hash(b"ours")),
      theirs: Key::from(blake3::hash(b"theirs")),
    })
  })?;

  assert_eq!(
    (outcome.superseded.len(), outcome.finished.len(), outcome.failed.len()),
    (1, 1, 0),
    "{outcome:?}"
  );
  assert_eq!(
    outcome.arenas, GIVEN_BACK,
    "the superseded run's arena was given back, so the other fold's took its place in the pool of one"
  );

  Ok(())
}
