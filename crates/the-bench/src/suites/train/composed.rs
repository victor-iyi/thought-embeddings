//! A run through the whole stack: recipe, parts, program and lifecycle, from a spec to the record it publishes.

use std::sync::OnceLock;

use the::compute::NUMERICS_EPOCH;
use the::runs::RunReader;
use the::runs::artifacts::StatePart;
use the::runs::event::Event;
use the::store::{Cancel, Key, now_unix_s};
use the::train::feed::FeedMode;
use the::train::keys::RunSpec;
use the::train::lifecycle::Point;
use the::train::recipe::Exec;
use the::train::{FinishedRun, Outcome};
use the_train::testing::{HashedText, scratch_spec};

use crate::error::BenchError;
use crate::suites::feed::rig::Rig;
use crate::suites::view::dataset::{DATASET, TASKS};

/// The exec settings of every run here: the feed in stream mode, as the hand-written loop reads it.
pub(super) fn exec() -> Exec {
  Exec {
    feed: FeedMode::Stream,
    ..Exec::default()
  }
}

/// A scratch run of the rig's recipe on fold 0 under `seed`, named `arm` so that two runs of one seed are two runs.
///
/// # Errors
///
/// [`BenchError::Other`] for a recipe whose unit the view does not split by, and the view's errors.
pub(super) fn spec(rig: &Rig, seed: u64, arm: &str) -> Result<RunSpec, BenchError> {
  let mut spec = scratch_spec(rig.store(), DATASET, &TASKS, rig.recipe.clone(), 0, seed).map_err(BenchError::other)?;
  arm.clone_into(&mut spec.arm);

  Ok(spec)
}

/// Runs `spec` to its record under `exec`.
///
/// # Errors
///
/// [`BenchError::Other`] for a run that fails, stops or is held by another process.
pub(super) fn finish(rig: &Rig, spec: &RunSpec, exec: &Exec) -> Result<FinishedRun, BenchError> {
  let outcome = the::train::run(rig.store(), spec, rig.compute, exec, &HashedText, None, &Cancel::new())
    .map_err(BenchError::other)?;

  match outcome {
    Outcome::Finished(run) | Outcome::Hit(run) => Ok(run),
    other => Err(BenchError::other(format!("the run did not finish: {other:?}"))),
  }
}

/// The scalar the program logs the time of each of its validation scorings under.
pub(super) const EVALUATE_MS: &str = "time/evaluate_ms";

/// Runs `spec` to its record under `exec`, and says when its program started: the unix seconds at which the attempt
/// had joined its chain and built the program, before its first update.
///
/// # Errors
///
/// [`BenchError::Other`] for a run that fails, stops or is held by another process, or one that never started.
#[expect(
  clippy::result_large_err,
  reason = "a lifecycle hook returns the crate's `TrainError`, as `Lifecycle::with_hook` takes it"
)]
pub(super) fn finish_timed(rig: &Rig, spec: &RunSpec, exec: &Exec) -> Result<(FinishedRun, f64), BenchError> {
  let started = OnceLock::new();
  let cancel = Cancel::new();

  let outcome = the::train::contrastive::run_with(
    rig.store(),
    spec,
    rig.compute,
    exec,
    &HashedText,
    &cancel,
    |lifecycle| {
      lifecycle.with_hook(Box::new(|point| {
        if matches!(point, Point::Started) {
          let _ = started.set(now_unix_s());
        }

        Ok(())
      }))
    },
  )
  .map_err(BenchError::other)?;

  let run = match outcome {
    Outcome::Finished(run) => run,
    other => return Err(BenchError::other(format!("the run did not finish: {other:?}"))),
  };
  let started = started
    .get()
    .copied()
    .ok_or_else(|| BenchError::other("the run finished without starting its program"))?;

  Ok((run, started))
}

/// The unix seconds at which the program logged the scalars of update `total`: the end of its last update, the
/// scalar ring read, before the validation scoring that follows it.
///
/// # Errors
///
/// [`BenchError::Other`] for a log that does not read or holds no scalars of that update.
pub(super) fn last_update_at(rig: &Rig, run: &FinishedRun, total: u64) -> Result<f64, BenchError> {
  let reader = RunReader::open(rig.store(), &run.key(), NUMERICS_EPOCH).map_err(BenchError::other)?;

  reader
    .lines()
    .iter()
    .filter(|read| !read.lost && read.line.u == total)
    .find_map(|read| match &read.line.event {
      Event::Scalars { v, .. } if !v.keys().any(|name| name.as_str() == EVALUATE_MS) => Some(read.line.t),
      _ => None,
    })
    .ok_or_else(|| BenchError::other("the run's log has no scalars of its last update"))
}

/// The weights digest of the full state at the last update, as the run's log records it.
///
/// # Errors
///
/// [`BenchError::Other`] for a log that does not read or holds no such state.
pub(super) fn end_weights(rig: &Rig, run: &FinishedRun, total: u64) -> Result<Key, BenchError> {
  let reader = RunReader::open(rig.store(), &run.key(), NUMERICS_EPOCH).map_err(BenchError::other)?;

  reader
    .lines()
    .iter()
    .filter(|read| !read.lost)
    .find_map(|read| match &read.line.event {
      Event::State {
        weights,
        unit,
        part: StatePart::Full,
        ..
      } if *unit == total => Some(*weights),
      _ => None,
    })
    .ok_or_else(|| BenchError::other("the run's log has no full state at its last update"))
}

/// The milliseconds each of the run's evaluations took, as the program logged them.
///
/// # Errors
///
/// [`BenchError::Other`] for a log that does not read.
pub(super) fn evaluation_ms(rig: &Rig, run: &FinishedRun) -> Result<Vec<f64>, BenchError> {
  let reader = RunReader::open(rig.store(), &run.key(), NUMERICS_EPOCH).map_err(BenchError::other)?;

  Ok(
    reader
      .lines()
      .iter()
      .filter(|read| !read.lost)
      .filter_map(|read| match &read.line.event {
        Event::Scalars { v, .. } => v
          .iter()
          .find(|(name, _)| name.as_str() == EVALUATE_MS)
          .map(|(_, value)| *value),
        _ => None,
      })
      .collect(),
  )
}
