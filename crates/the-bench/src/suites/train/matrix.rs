//! The matrix rows that compare a worker's overlaps on one workload, and the launcher's pre-scan of finished runs.

use std::time::Instant;

use the::compute::NUMERICS_EPOCH;
use the::runs::RunReader;
use the::runs::event::Event;
use the::store::testing::tier::Probe;
use the::store::{Cancel, DirTier, Key, Store};
use the::train::matrix::{Fleet, WorkOptions, matrix, work};
use the_train::matrix::{Overlap, work_overlapped};
use the_train::testing::HashedText;

use super::Shared;
use super::composed::EVALUATE_MS;
use super::workers::{OVERLAP_SEEDS, PRESCAN_SEEDS, catalog, plan_for, worker};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::feed::rig::Rig;
use crate::suites::slow::with_slow_tier;

/// Runs of each overlapped row: their seeds shared out evenly.
const OVERLAP_RUNS: u64 = (OVERLAP_SEEDS.end - OVERLAP_SEEDS.start) / 3;

/// The three overlaps compared on the same evaluated workload: the worker's default, every overlap off, and the
/// default with the next run's model built while the last held-out read is queued.
fn overlaps() -> [(&'static str, Overlap); 3] {
  let mut uploads = Overlap::default();
  uploads.uploads = true;

  [
    ("matrix/2-runs/slots-1/evaluated", Overlap::default()),
    ("matrix/2-runs/slots-1/serial", Overlap::none()),
    ("matrix/2-runs/slots-1/uploads", uploads),
  ]
}

/// The unix seconds of the first and the last training scalars of `run`: its first and last logged update.
///
/// # Errors
///
/// [`BenchError::Other`] for a log that does not read or holds no training scalars.
fn updates_span(rig: &Rig, run: &Key) -> Result<(f64, f64), BenchError> {
  let reader = RunReader::open(rig.store(), run, NUMERICS_EPOCH).map_err(BenchError::other)?;
  let times: Vec<f64> = reader
    .lines()
    .iter()
    .filter(|read| !read.lost)
    .filter_map(|read| match &read.line.event {
      Event::Scalars { v, .. } if !v.keys().any(|name| name.as_str() == EVALUATE_MS) => Some(read.line.t),
      _ => None,
    })
    .collect();

  match (times.first(), times.last()) {
    (Some(&first), Some(&last)) => Ok((first, last)),
    _ => Err(BenchError::other("a finished run's log holds no training scalars")),
  }
}

/// The share of `wall` seconds between one run's last logged update and the next run's first, over `runs`.
///
/// # Errors
///
/// As [`updates_span`].
fn idle_share(rig: &Rig, runs: &[Key], wall: f64) -> Result<f64, BenchError> {
  let mut spans = runs
    .iter()
    .map(|run| updates_span(rig, run))
    .collect::<Result<Vec<_>, _>>()?;

  spans.sort_by(|a, b| a.0.total_cmp(&b.0));

  let idle: f64 = spans.windows(2).map(|pair| (pair[1].0 - pair[0].1).max(0.0)).sum();

  Ok(idle / wall)
}

/// `matrix/2-runs/slots-1/{evaluated,serial,uploads}`: two runs of one fold on one slot, each evaluated, under each of
/// the three overlaps; each prints the device's idle share between its runs.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run cannot be planned or a planned run does not finish.
pub(super) fn overlapped(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  for (index, (name, overlap)) in (0_u64..).zip(overlaps()) {
    suite.bench_once(name, |b| {
      let rig = shared.rig.get(b.scratch())?;
      let dir = b.scratch_dir()?;
      let catalog = catalog(rig, dir.path())?;
      // Seeds of their own per row, so no row finds another's runs finished.
      let first = OVERLAP_SEEDS.start + OVERLAP_RUNS * index;
      let seeds: Vec<u64> = (first..first + OVERLAP_RUNS).collect();
      let plan = plan_for(rig, &catalog, &seeds)?;
      // Each run evaluated: the tail scores while the next run trains, and the uploads overlap builds inside the
      // held-out embedding.
      let options = WorkOptions {
        evaluate: true,
        ..worker(1)
      };
      let notes = &mut shared.notes;

      b.throughput_items(OVERLAP_RUNS);

      b.try_iter(|| {
        let started = Instant::now();
        let outcome = work_overlapped(
          rig.store(),
          &plan,
          rig.compute,
          &options,
          &HashedText,
          &Cancel::new(),
          overlap,
        )
        .map_err(BenchError::other)?;
        let wall = started.elapsed().as_secs_f64();

        check(
          outcome.finished.len() as u64 == OVERLAP_RUNS && outcome.failed.is_empty(),
          "both planned runs are trained and evaluated",
        )?;

        let share = idle_share(rig, &outcome.finished, wall)?;

        notes.push(format!(
          "matrix: {name}: the device waited {:.1} % of the call's {wall:.2} s between one run's last logged update \
           and the next run's first",
          share * 100.0
        ));

        Ok(outcome)
      })
    })?;
  }

  Ok(())
}

/// `matrix/prescan/16-runs/slow-tier/launcher`: the launcher's call over `prescan` runs finished only on the tier,
/// which finds them all in one pre-scan and starts no worker.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run cannot be planned or trained, or the launcher does not find every run
/// finished.
pub(super) fn launcher(
  suite: &mut Suite,
  shared: &mut Shared,
  prescan: u64,
  latency: std::time::Duration,
) -> Result<(), BenchError> {
  suite.bench("matrix/prescan/16-runs/slow-tier/launcher", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let scratch = b.scratch();
    let dir = scratch.dir()?;
    let drive = scratch.dir()?;
    let catalog = catalog(rig, dir.path())?;
    // The seeds of `matrix/prescan/16-runs/slow-tier`: finished already when that row ran first.
    let seeds: Vec<u64> = (PRESCAN_SEEDS.start..PRESCAN_SEEDS.start + prescan).collect();
    let plan = plan_for(rig, &catalog, &seeds)?;

    let trained =
      work(rig.store(), &plan, rig.compute, &worker(1), &HashedText, &Cancel::new()).map_err(BenchError::other)?;

    check(
      (trained.finished.len() + trained.hits.len()) as u64 == prescan,
      "every planned run is trained",
    )?;

    let uploader = Store::clone(rig.store()).with_remote(DirTier::open(drive.path())?);

    check(uploader.push()? > 0, "the runs and their inputs reach the tier")?;

    let probe = Probe::new(latency);
    let reader = probe.clone();

    b.throughput_items(prescan);
    // The whole launcher call: the plan's read and the listing after the pre-scan ask the tier too.
    b.ops("tier calls", move || reader.total());

    b.try_iter_with_setup(
      || with_slow_tier(scratch, drive.path(), &probe),
      |(local, store)| {
        let fleet = Fleet {
          devices: vec!["flex".to_owned()],
          slots: 1,
          remote: true,
          tier: None,
          exe: std::path::PathBuf::from("the-bench-never-starts-a-worker"),
          force: false,
          free_bytes: u64::MAX,
        };

        let outcome = matrix(&store, &plan, &fleet, &worker(1).exec, &Cancel::new()).map_err(BenchError::other)?;

        check(
          outcome.workers.is_empty() && outcome.hits.len() as u64 == prescan,
          "every run is found finished: the pre-scan is all the work there is",
        )?;

        Ok((local, outcome))
      },
    )
  })?;

  Ok(())
}
