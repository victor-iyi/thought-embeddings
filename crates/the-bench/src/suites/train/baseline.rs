//! The rows that count what a step, a drain, an evaluation, a start and a matrix cost today, for the stages that make
//! each cheaper to compare with.

use std::cell::Cell;

use the::compute::Backend;
use the::store::testing::tier::{Probe, SlowTier};
use the::store::{Cancel, DirTier, Store};
use the::train::catalog::PlanOptions;
use the::train::contrastive::{prepare_run, program, run_with};
use the::train::feed::FeedMode;
use the::train::lifecycle::Point;
use the::train::matrix::{WorkOptions, work};
use the::train::{Outcome, evaluate};
use the_train::testing::HashedText;

use super::Shared;
use super::composed::{self, exec, finish};
use super::direct::Direct;
use super::workers::{MATRIX_SEEDS, PRESCAN_SEEDS, catalog, plan_for, worker};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::feed::rig::{Rig, SEED};
use crate::suites::slow::{TIER_LATENCY, with_slow_tier};
use crate::suites::view::dataset::DATASET;

/// Updates `step/flex` takes before the clock, so the first step's allocations and compiles are behind it.
const WARM_UPDATES: u64 = 3;

/// Updates of `drain/sync-points-per-100`, each with a scalar logged.
const DRAIN_UPDATES: u64 = 100;

/// The same in a quick run.
const QUICK_DRAIN_UPDATES: u64 = 10;

/// Runs of `matrix/2-runs/slots-1`.
const MATRIX_RUNS: u64 = MATRIX_SEEDS.end - MATRIX_SEEDS.start;

/// Finished runs `matrix/prescan/16-runs/slow-tier` finds on the tier.
const PRESCAN_RUNS: u64 = PRESCAN_SEEDS.end - PRESCAN_SEEDS.start;

/// The same in a quick run.
const QUICK_PRESCAN_RUNS: u64 = 4;

/// The rows of one training step and of the scalar drain, on the shared rig.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run fails or a row does not measure what it says.
///
/// # Examples
///
/// Shown in use by [`benchmarks`], which runs it first.
fn step_rows(suite: &mut Suite, shared: &mut Shared, drain: u64) -> Result<(), BenchError> {
  suite.bench("step/flex", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let mut run = Direct::new(rig, SEED, FeedMode::Stream)?;

    for _ in 0..WARM_UPDATES {
      run.update()?;
    }

    run.settle()?;

    if rig.compute.identity().id.backend != Backend::Flex {
      shared
        .notes
        .push("step: step/flex ran on another backend than Flex".to_owned());
    }

    b.throughput_items(1);

    // One update, then the wait for the device and the scalar ring: the step as a run's log sees it end.
    b.try_iter(|| {
      run.update()?;
      run.settle()
    })
  })?;

  suite.bench("drain/sync-points-per-100", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let mut run = Direct::new(rig, SEED, FeedMode::Stream)?;

    run.log_every(1);

    for _ in 0..WARM_UPDATES {
      run.update()?;
    }

    run.settle()?;

    b.throughput_items(drain);

    // A scalar is logged after each update, so the ring is read once for each of them.
    b.try_iter(|| {
      for _ in 0..drain {
        run.update()?;
      }

      run.settle()
    })
  })?;

  Ok(())
}

/// The benchmarks of the training step, its drain, an evaluation, a start and the matrix.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run fails, does not finish, or a worker call does not train or find what a row
/// says it does.
pub(super) fn benchmarks(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  let drain = suite.sized(DRAIN_UPDATES, QUICK_DRAIN_UPDATES);
  let prescan = suite.sized(PRESCAN_RUNS, QUICK_PRESCAN_RUNS);
  let latency = suite.sized(TIER_LATENCY, std::time::Duration::ZERO);

  step_rows(suite, shared, drain)?;

  let counter = Cell::new(0_u64);

  suite.bench("evaluate/reads-hidden", |b| {
    let rig = shared.rig.get(b.scratch())?;

    b.samples(3);

    b.try_iter_with_setup(
      || {
        // A run of its own each time: a store that holds a run's report answers at once.
        counter.set(counter.get() + 1);

        finish(
          rig,
          &composed::spec(rig, SEED, &format!("evaluate-{}", counter.get()))?,
          &exec(),
        )
      },
      |run| {
        let report = evaluate(rig.store(), &run, rig.compute, &Cancel::new()).map_err(BenchError::other)?;

        check(
          report.outcome() == the::store::Outcome::Created,
          "the held-out evaluation is made, not found",
        )?;

        Ok((report, run))
      },
    )
  })?;

  suite.bench("start/cold", |b| {
    let rig = shared.rig.get(b.scratch())?;

    b.samples(3);

    b.try_iter(|| {
      // A new arm each time: a run that exists is continued, not started.
      counter.set(counter.get() + 1);

      let spec = composed::spec(rig, SEED, &format!("start-{}", counter.get()))?;
      let cancel = Cancel::new();
      let trigger = cancel.clone();

      // Stopped as soon as the program has started: the run ends at its first finished update.
      #[expect(
        clippy::result_large_err,
        reason = "a lifecycle hook returns the crate's `TrainError`, as `Lifecycle::with_hook` takes it"
      )]
      let outcome = run_with(
        rig.store(),
        &spec,
        rig.compute,
        &exec(),
        &HashedText,
        &cancel,
        |lifecycle| {
          lifecycle.with_hook(Box::new(move |point| {
            if matches!(point, Point::Started) {
              trigger.cancel();
            }

            Ok(())
          }))
        },
      )
      .map_err(BenchError::other)?;

      check(
        matches!(outcome, Outcome::Stopped { .. }),
        "the run stops after its first update",
      )?;

      Ok(outcome)
    })
  })?;

  suite.bench("start/program", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let spec = composed::spec(rig, SEED, "program")?;
    let prepared = prepare_run(rig.store(), &spec, &HashedText, &Cancel::new()).map_err(BenchError::other)?;

    b.samples(3);

    // The program as a run builds it before its first update: the scorer, the text table, the model on the device.
    b.try_iter(|| program(rig.store(), &prepared, rig.compute, &exec(), &Cancel::new()).map_err(BenchError::other))
  })?;

  plans(suite, shared, prescan, latency)?;
  matrix(suite, shared, prescan, latency)
}

/// `plan/16-runs/warm` and `plan/16-runs/slow-tier/remote`: a plan of one fold's sixteen seeds whose inputs the store
/// holds, made again; and the same plan pushed to a slow tier, which is asked what it lacks.
fn plans(suite: &mut Suite, shared: &mut Shared, prescan: u64, latency: std::time::Duration) -> Result<(), BenchError> {
  let seeds: Vec<u64> = (PRESCAN_SEEDS.start..PRESCAN_SEEDS.start + prescan).collect();

  suite.bench("plan/16-runs/warm", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let dir = b.scratch_dir()?;
    let catalog = catalog(rig, dir.path())?;

    // Planned once before the clock: every input is then in the store.
    plan_for(rig, &catalog, &seeds)?;

    b.throughput_items(prescan);
    b.try_iter(|| plan_for(rig, &catalog, &seeds))
  })?;

  suite.bench("plan/16-runs/slow-tier/remote", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let scratch = b.scratch();
    let dir = scratch.dir()?;
    let drive = scratch.dir()?;
    let catalog = catalog(rig, dir.path())?;
    let probe = Probe::new(latency);
    let reader = probe.clone();
    let store = Store::clone(rig.store()).with_remote(SlowTier::new(DirTier::open(drive.path())?, probe.clone()));
    let options = PlanOptions {
      remote: true,
      ..plan_options(rig, &seeds)?
    };

    b.throughput_items(prescan);
    b.ops("tier calls", move || reader.total());

    // Each time the plan and its bills are on the tier already, and every input is still asked about.
    b.try_iter(|| {
      the::train::plan(
        &store,
        &catalog,
        "bench",
        DATASET,
        &options,
        &HashedText,
        &Cancel::new(),
      )
      .map_err(BenchError::other)
    })
  })
}

/// The options of [`plan_for`]'s plan: the rig's first fold over `seeds`, arm `base`.
///
/// # Errors
///
/// [`BenchError::Other`] for a split with no fold.
fn plan_options(rig: &Rig, seeds: &[u64]) -> Result<PlanOptions, BenchError> {
  let held_out = rig
    .splits
    .folds()
    .first()
    .map(|fold| fold.held_out.clone())
    .ok_or_else(|| BenchError::other("the split has no fold"))?;

  Ok(PlanOptions {
    arms: Some(vec!["base".to_owned()]),
    folds: Some(vec![held_out]),
    seeds: Some(seeds.to_vec()),
    ..PlanOptions::default()
  })
}

/// `matrix/2-runs/slots-1` and `matrix/prescan/16-runs/slow-tier`: a worker call that trains, and one that only looks;
/// each followed by its rows in [`super::matrix`].
fn matrix(
  suite: &mut Suite,
  shared: &mut Shared,
  prescan: u64,
  latency: std::time::Duration,
) -> Result<(), BenchError> {
  suite.bench_once("matrix/2-runs/slots-1", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let dir = b.scratch_dir()?;
    let catalog = catalog(rig, dir.path())?;
    let seeds: Vec<u64> = MATRIX_SEEDS.collect();
    let plan = plan_for(rig, &catalog, &seeds)?;

    b.throughput_items(MATRIX_RUNS);

    b.try_iter(|| {
      let outcome =
        work(rig.store(), &plan, rig.compute, &worker(1), &HashedText, &Cancel::new()).map_err(BenchError::other)?;

      check(
        outcome.finished.len() as u64 == MATRIX_RUNS && outcome.failed.is_empty(),
        "both planned runs are trained",
      )?;

      Ok(outcome)
    })
  })?;

  super::matrix::overlapped(suite, shared)?;

  suite.bench("matrix/prescan/16-runs/slow-tier", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let scratch = b.scratch();
    let dir = scratch.dir()?;
    let drive = scratch.dir()?;
    let catalog = catalog(rig, dir.path())?;
    let seeds: Vec<u64> = (PRESCAN_SEEDS.start..PRESCAN_SEEDS.start + prescan).collect();
    let plan = plan_for(rig, &catalog, &seeds)?;

    // Trained once and uploaded whole: every run is finished and on the tier, and the reader's store holds none.
    let trained =
      work(rig.store(), &plan, rig.compute, &worker(1), &HashedText, &Cancel::new()).map_err(BenchError::other)?;

    check(trained.finished.len() as u64 == prescan, "every planned run is trained")?;

    let uploader = Store::clone(rig.store()).with_remote(DirTier::open(drive.path())?);

    check(uploader.push()? > 0, "the runs and their inputs reach the tier")?;

    let probe = Probe::new(latency);
    let reader = probe.clone();

    b.throughput_items(prescan);
    b.ops("tier calls", move || reader.total());

    b.try_iter_with_setup(
      || with_slow_tier(scratch, drive.path(), &probe),
      |(local, store)| {
        let options = WorkOptions {
          remote: true,
          ..worker(1)
        };

        let outcome =
          work(&store, &plan, rig.compute, &options, &HashedText, &Cancel::new()).map_err(BenchError::other)?;

        check(
          outcome.finished.is_empty() && outcome.hits.len() as u64 == prescan,
          "every run is found finished: the pre-scan is all the work there is",
        )?;

        Ok((local, outcome))
      },
    )
  })?;

  super::matrix::launcher(suite, shared, prescan, latency)
}

#[cfg(test)]
mod tests;
