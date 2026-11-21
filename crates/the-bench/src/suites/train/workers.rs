//! Runs trained at once: a worker's slots, and the resident arena its runs share.

use std::cell::Cell;
use std::ops::Range;
use std::path::Path;

use the::store::Cancel;
use the::train::catalog::{Catalog, PlanOptions};
use the::train::feed::FeedMode;
use the::train::matrix::{WorkOptions, WorkOutcome, work};
use the::train::recipe::Exec;
use the_train::testing::HashedText;

use super::Shared;
use super::composed::{self, finish};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::feed::rig::{Rig, SEED};
use crate::suites::view::dataset::DATASET;
use crate::table::bytes;

/// The runs of one worker call: one fold, this many seeds.
const SEEDS: u64 = 4;

/// The seed of the first run of a worker call, far from every other benchmark's.
const FIRST_SEED: u64 = SEED + 10_000;

/// The worker calls the suite makes, each with seeds of its own (three slot counts): the experiment lists every one of
/// them.
const CALLS: u64 = 3;

/// The arm the runs alone train under: `slots/1`'s seeds again, as runs of their own rather than hits on the pooled
/// call's.
const ALONE: &str = "alone";

/// Seeds the catalogue lists beyond the worker calls', for the rows that plan runs of their own: two for the matrix
/// of two runs, four for the journey's, sixteen for the pre-scan of finished runs, two spare, and two for each of the
/// three overlapped matrix rows.
pub(crate) const SPARE_SEEDS: u64 = 30;

/// The first seed of those: no worker call uses it.
pub(crate) const FIRST_SPARE: u64 = FIRST_SEED + CALLS * SEEDS;

/// The seeds of `matrix/2-runs/slots-1`.
pub(crate) const MATRIX_SEEDS: Range<u64> = FIRST_SPARE..FIRST_SPARE + 2;

/// The seeds of `journey/matrix-4-flex`, which its old path trains again on a rig of its own.
pub(crate) const JOURNEY_SEEDS: Range<u64> = MATRIX_SEEDS.end..MATRIX_SEEDS.end + 4;

/// The seeds of `matrix/prescan/16-runs/slow-tier` and its launcher row, at full size; a quick run plans the first few.
pub(crate) const PRESCAN_SEEDS: Range<u64> = JOURNEY_SEEDS.end..JOURNEY_SEEDS.end + 16;

/// The seeds of the three overlapped matrix rows, two each, past two spare seeds.
pub(crate) const OVERLAP_SEEDS: Range<u64> = PRESCAN_SEEDS.end + 2..PRESCAN_SEEDS.end + 8;

/// The catalogue of the suite: one experiment on the suite's dataset, with the leave-one-subject-out protocol; the
/// recipe is written beside it.
const CATALOG: &str = r#"schema = 3

[[protocol]]
name = "loso"
scope = "within"
description = "Leave one subject out: train on the others, select on two of them, score the one left out"
requires = ["subjects.multi"]
min_subjects = 4
validation = 2
split_seed = 0

[[experiment]]
name = "bench"
honours = "Nobody: a benchmark on synthetic readers"
role = "baseline"
status = "unmeasured"
change = "The recipe of the benchmark suites, on synthetic readers"
recipe = "recipes/bench.toml"
requires = [REQUIRES]
protocols = ["loso"]
datasets = ["bench-readers"]
tasks = { bench-readers = ["listen", "read"] }
seeds = [SEEDS]

  [[experiment.arm]]
  name = "base"
"#;

/// Writes the catalogue and the rig's recipe into `dir` and reads them back.
///
/// # Errors
///
/// [`BenchError::Other`] when a file cannot be written or the catalogue does not read.
pub(crate) fn catalog(rig: &Rig, dir: &Path) -> Result<Catalog, BenchError> {
  let io = |path: &Path| {
    let path = path.to_path_buf();

    move |source| BenchError::Io { path, source }
  };

  std::fs::create_dir_all(dir.join("recipes")).map_err(io(dir))?;
  let seeds: Vec<String> = (FIRST_SEED..FIRST_SPARE + SPARE_SEEDS)
    .map(|seed| seed.to_string())
    .collect();
  // An experiment lists exactly what its recipe's parts need of a dataset.
  let requires: Vec<String> = rig.recipe.requires().iter().map(|need| format!("\"{need}\"")).collect();
  let text = CATALOG
    .replace("SEEDS", &seeds.join(", "))
    .replace("REQUIRES", &requires.join(", "));

  std::fs::write(dir.join("catalog.toml"), text).map_err(io(dir))?;

  let recipe = dir.join("recipes/bench.toml");
  std::fs::write(&recipe, rig.recipe.to_toml().map_err(BenchError::other)?).map_err(io(&recipe))?;

  Catalog::read(dir).map_err(BenchError::other)
}

/// The plan of the first fold of the catalogue's experiment over `seeds`.
///
/// # Errors
///
/// [`BenchError::Other`] for a split with no fold or a plan that does not build.
pub(crate) fn plan_for(rig: &Rig, catalog: &Catalog, seeds: &[u64]) -> Result<the::train::Plan, BenchError> {
  let held_out = rig
    .splits
    .folds()
    .first()
    .map(|fold| fold.held_out.clone())
    .ok_or_else(|| BenchError::other("the split has no fold"))?;

  let options = PlanOptions {
    arms: Some(vec!["base".to_owned()]),
    folds: Some(vec![held_out]),
    seeds: Some(seeds.to_vec()),
    ..PlanOptions::default()
  };

  the::train::plan(
    rig.store(),
    catalog,
    "bench",
    DATASET,
    &options,
    &HashedText,
    &Cancel::new(),
  )
  .map_err(BenchError::other)
}

/// The options of a worker that trains `slots` runs at once from the resident feed.
pub(crate) fn worker(slots: usize) -> WorkOptions {
  WorkOptions {
    slots,
    exec: Exec {
      feed: FeedMode::Resident,
      ..Exec::default()
    },
    ..WorkOptions::new("the-bench")
  }
}

/// A worker's call over one fold and `seeds`, resident, with `slots` runs at once.
///
/// # Errors
///
/// [`BenchError::Other`] for a plan or a worker that fails, and [`BenchError::Check`] when a run does not finish.
fn call(rig: &Rig, catalog: &Catalog, seeds: &[u64], slots: usize) -> Result<WorkOutcome, BenchError> {
  let plan = plan_for(rig, catalog, seeds)?;
  let outcome = work(
    rig.store(),
    &plan,
    rig.compute,
    &worker(slots),
    &HashedText,
    &Cancel::new(),
  )
  .map_err(BenchError::other)?;

  check(
    outcome.finished.len() == seeds.len() && outcome.failed.is_empty(),
    "every run of the plan finishes",
  )?;

  Ok(outcome)
}

/// The benchmarks `slots/{1,2,4}` and `worker/resident/one-fold-4-seeds/no-pool`, in a full run only. `slots/1` is
/// the pooled call: one worker, one slot, the four runs sharing one resident arena, against which the same four seeds
/// trained alone compare.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run fails.
pub(super) fn benchmarks(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  // Minutes of training at real sizes and nothing to learn at a quick run's: a worker call's unit test covers the code.
  if suite.quick() {
    return Ok(());
  }

  let counter = Cell::new(0_u64);
  let mut tally = None;
  let mut pooled: Option<Vec<u64>> = None;
  let mut arena = 0;

  // Seeds no earlier call used: a run already in the store would be a hit, and no work.
  let fresh = || -> Vec<u64> {
    let first = FIRST_SEED + counter.get() * SEEDS;
    counter.set(counter.get() + 1);

    (first..first + SEEDS).collect()
  };

  for slots in [1_usize, 2, 4] {
    let name = format!("slots/{slots}");

    suite.bench_once(&name, |b| {
      let rig = shared.rig.get(b.scratch())?;
      let scratch = b.scratch().dir()?;
      let catalog = catalog(rig, scratch.path())?;
      let seeds = fresh();

      arena = rig.source()?.arena_bytes();
      b.throughput_items(SEEDS);

      b.try_iter(|| {
        let outcome = call(rig, &catalog, &seeds, slots)?;

        if slots == 1 {
          tally = Some(outcome.arenas);
        }

        Ok(outcome)
      })?;

      if slots == 1 {
        pooled = Some(seeds);
      }

      Ok(())
    })?;
  }

  if let Some(tally) = &tally {
    shared.notes.push(format!(
      "worker: slots/1 is the pooled call: four seeds of one fold, resident, one slot: {} built, {} shared, {} \
       unshared, at most {} held; the device holds {} of arena in all, an arena being {}",
      tally.built,
      tally.shared,
      tally.unshared,
      tally.most_held,
      bytes(tally.built * arena),
      bytes(arena)
    ));
  }

  suite.bench_once("worker/resident/one-fold-4-seeds/no-pool", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let same = pooled.is_some();
    // `slots/1`'s seeds under an arm of their own; seeds no call used when that row was filtered out.
    let seeds = pooled
      .take()
      .unwrap_or_else(|| (FIRST_SEED + CALLS * SEEDS..FIRST_SEED + (CALLS + 1) * SEEDS).collect());
    let exec = Exec {
      feed: FeedMode::Resident,
      ..Exec::default()
    };

    arena = rig.source()?.arena_bytes();
    b.throughput_items(SEEDS);

    b.try_iter(|| {
      // Each run is started alone, as `the train run` starts one: it builds an arena of its own.
      for &seed in &seeds {
        finish(rig, &composed::spec(rig, seed, ALONE)?, &exec)?;
      }

      Ok(())
    })?;

    shared.notes.push(format!(
      "worker: {} trained one run at a time, each building its own arena: 4 built, {} of arena in all; compare with \
       slots/1, whose single arena is the saving",
      if same {
        "slots/1's four seeds"
      } else {
        "four seeds (slots/1 did not run)"
      },
      bytes(SEEDS * arena)
    ));

    Ok(())
  })?;

  if let (Some(pooled), Some(alone)) = (
    suite.median_ns("slots/1"),
    suite.median_ns("worker/resident/one-fold-4-seeds/no-pool"),
  ) {
    suite.note(format!(
      "worker: the pooled call (slots/1) took {:.2} times the time of the runs alone",
      pooled / alone
    ));
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::scratch::Scratch;
  use crate::suites::feed::rig;
  use crate::testing::TestResult;

  #[test]
  fn a_pooled_worker_call_finishes_every_run_of_its_fold_on_one_arena() -> TestResult {
    let rig = rig::for_tests()?;
    let dir = Scratch::under(Some(the::store::scratch_root()?)).dir()?;
    let catalog = catalog(&rig, dir.path())?;
    let seeds: Vec<u64> = (FIRST_SEED..FIRST_SEED + SEEDS).collect();

    let outcome = call(&rig, &catalog, &seeds, 1)?;

    assert_eq!(outcome.finished.len(), seeds.len());
    assert_eq!(outcome.arenas.built, 1, "one slot builds one arena and shares it");

    Ok(())
  }

  /// Every row's seeds among the spares, in the order they are listed.
  const SPARE_ROWS: [Range<u64>; 4] = [MATRIX_SEEDS, JOURNEY_SEEDS, PRESCAN_SEEDS, OVERLAP_SEEDS];

  #[test]
  fn the_rows_planning_spare_seeds_never_share_one_and_stay_in_the_catalogue() {
    for pair in SPARE_ROWS.windows(2) {
      assert!(
        pair[0].end <= pair[1].start,
        "{:?} ends before {:?} starts",
        pair[0],
        pair[1]
      );
    }

    for row in &SPARE_ROWS {
      assert!(!row.is_empty() && row.start >= FIRST_SPARE, "{row:?} plans spare seeds");
    }

    const {
      assert!(
        OVERLAP_SEEDS.end <= FIRST_SPARE + SPARE_SEEDS,
        "the last row's seeds are in the catalogue"
      );
    }
  }
}
