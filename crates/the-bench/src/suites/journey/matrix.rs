//! `journey/matrix-4-flex`: the planned runs of the demo experiment, trained on one slot; and its old path, the same
//! runs with every overlap of the worker off.

use std::cell::RefCell;

use the::store::Cancel;
use the::train::matrix::{WorkOutcome, work};
use the_train::matrix::{Overlap, work_overlapped};
use the_train::testing::HashedText;

use super::MATRIX_RUNS;
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::compute::device;
use crate::suites::feed::rig::LazyRig;
use crate::suites::train::workers::{JOURNEY_SEEDS, catalog, plan_for, worker};

/// The benchmarks `journey/matrix-4-flex` and `journey/matrix-4-flex/old-path`.
///
/// The old path trains the same seeds on a rig of its own (a second store over the same synthetic dataset), so both
/// rows plan the same runs; it then checks that it finished the same runs, in the same order, as the new path.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the device does not resolve, a run cannot be planned, a planned run does not finish,
/// or the two paths' outcomes differ.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let compute = device::shared(suite)?;
  let rig = LazyRig::new(compute, suite.quick());
  let old_rig = LazyRig::new(compute, suite.quick());
  let seeds: Vec<u64> = JOURNEY_SEEDS.collect();
  let newest: RefCell<Option<WorkOutcome>> = RefCell::new(None);

  suite.bench_once("journey/matrix-4-flex", |b| {
    let rig = rig.get(b.scratch())?;
    let dir = b.scratch_dir()?;
    let catalog = catalog(rig, dir.path())?;
    let plan = plan_for(rig, &catalog, &seeds)?;

    b.throughput_items(MATRIX_RUNS);

    b.try_iter(|| {
      let outcome =
        work(rig.store(), &plan, rig.compute, &worker(1), &HashedText, &Cancel::new()).map_err(BenchError::other)?;

      check(
        outcome.finished.len() as u64 == MATRIX_RUNS && outcome.failed.is_empty(),
        "every planned run is trained",
      )?;

      newest.replace(Some(outcome.clone()));

      Ok(outcome)
    })
  })?;

  suite.bench_once("journey/matrix-4-flex/old-path", |b| {
    let rig = old_rig.get(b.scratch())?;
    let dir = b.scratch_dir()?;
    let catalog = catalog(rig, dir.path())?;
    let plan = plan_for(rig, &catalog, &seeds)?;

    b.throughput_items(MATRIX_RUNS);

    b.try_iter(|| {
      let outcome = work_overlapped(
        rig.store(),
        &plan,
        rig.compute,
        &worker(1),
        &HashedText,
        &Cancel::new(),
        Overlap::none(),
      )
      .map_err(BenchError::other)?;

      check(
        outcome.finished.len() as u64 == MATRIX_RUNS && outcome.failed.is_empty(),
        "every planned run is trained",
      )?;

      // Run alone (a filter naming only this row) there is no new path to compare with.
      if let Some(new) = newest.borrow().as_ref() {
        check(
          *new == outcome,
          "the old path and the new one finish the same runs with the same outcome",
        )?;
      }

      Ok(outcome)
    })
  })
}
