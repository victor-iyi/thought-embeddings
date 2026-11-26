//! A run stopped and resumed against one that was not.

use the::compute::Backend;
use the::nn::weights::{from_bpk, tensors};
use the::store::Cancel;
use the::train::FinishedRun;
use the::train::Outcome;
use the::train::lifecycle::Point;
use the_train::testing::HashedText;

use super::Shared;
use super::composed::{self, exec, finish};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::feed::rig::{Rig, SEED};

/// The seed of the runs `resume/max-difference` compares: not the benchmarks' own, so no run is found as a hit.
const RESUME_SEED: u64 = SEED + 1_000;

/// The selected weights of two finished runs, as the largest absolute difference of any element.
///
/// # Errors
///
/// [`BenchError::Other`] when a record holds no selected model or a model cannot be read.
fn max_difference(rig: &Rig, a: &FinishedRun, b: &FinishedRun) -> Result<f64, BenchError> {
  let load = |run: &FinishedRun| -> Result<_, BenchError> {
    let path = run.artifact().path("selected/model.bpk").map_err(BenchError::other)?;
    let bytes = std::fs::read(&path).map_err(|source| BenchError::Io { path, source })?;
    let (model, _) = from_bpk(rig.model(SEED)?, &bytes, rig.compute).map_err(BenchError::other)?;

    tensors(&model).map_err(BenchError::other)
  };

  let (first, second) = (load(a)?, load(b)?);

  check(
    first.len() == second.len() && !first.is_empty(),
    "both records hold the same tensors",
  )?;

  let mut largest = 0.0_f64;

  for (x, y) in first.iter().zip(&second) {
    check(
      x.path == y.path && x.bytes.len() == y.bytes.len(),
      "the tensors line up",
    )?;

    for (p, q) in x.bytes.as_chunks::<4>().0.iter().zip(y.bytes.as_chunks::<4>().0) {
      let (p, q) = (f32::from_le_bytes(*p), f32::from_le_bytes(*q));

      largest = largest.max(f64::from((p - q).abs()));
    }
  }

  Ok(largest)
}

/// The benchmark `resume/max-difference`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run fails, does not stop where it was asked to, or on Flex ends with weights that
/// differ from the uninterrupted run's.
#[expect(
  clippy::result_large_err,
  reason = "a lifecycle hook returns the crate's `TrainError`, as `Lifecycle::with_hook` takes it"
)]
pub(super) fn benchmarks(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  suite.bench_once("resume/max-difference", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let total = rig.updates()?;
    let stop_at = (total / 2).max(1);

    // Two runs of one recipe and seed under two names: the same work, two records.
    let straight = composed::spec(rig, RESUME_SEED, "straight")?;
    let resumed = composed::spec(rig, RESUME_SEED, "resumed")?;
    let mut difference = 0.0;

    b.try_iter(|| {
      let whole = finish(rig, &straight, &exec())?;

      // A state at every update, and a stop at the first one past the middle: the run is parked mid-way and resumed.
      let cancel = Cancel::new();
      let stop = cancel.clone();

      let stopped = the::train::contrastive::run_with(
        rig.store(),
        &resumed,
        rig.compute,
        &exec(),
        &HashedText,
        &cancel,
        |lifecycle| {
          lifecycle.with_unit_cadence(1).with_hook(Box::new(move |point| {
            if let Point::StatePublished { unit, .. } = point
              && unit >= stop_at
            {
              stop.cancel();
            }

            Ok(())
          }))
        },
      )
      .map_err(BenchError::other)?;

      check(
        matches!(stopped, Outcome::Stopped { .. }),
        "the interrupted run stops before its end",
      )?;

      let again = finish(rig, &resumed, &exec())?;

      difference = max_difference(rig, &whole, &again)?;

      Ok(again)
    })?;

    let exact = rig.compute.identity().id.backend == Backend::Flex;

    // On Flex a resumed run is the same run, to the bit; elsewhere replay is tolerant and the figure is the report.
    check(
      !exact || difference <= 0.0,
      "a resumed run ends where an uninterrupted one does, on Flex",
    )?;

    shared.notes.push(format!(
      "resume: stopped after update {stop_at} of {total} and resumed, the selected weights differ from an \
       uninterrupted run's by at most {difference:e}{}",
      if exact {
        " (0 is the promise on Flex)"
      } else {
        " (a device that reorders sums may differ)"
      }
    ));

    Ok(())
  })
}
