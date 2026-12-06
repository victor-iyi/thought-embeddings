//! Planning an epoch on the host, and packing a step's tiles: the work the feed's worker does before a device sees a
//! step.

use std::sync::Arc;

use the::train::feed::{Feed, FeedMode, FeedOptions, MaskSource, StepPlan};
use the::view::{Batch, UNSET};

use super::rig::{LazyRig, Rig, next_plan};
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Steps `pack/tiles` packs in one iteration, at full size.
const PACKED_STEPS: usize = 4;

/// The same in a quick run.
const QUICK_PACKED_STEPS: usize = 2;

/// The options of a feed that only plans: the worker cuts tiles and word places, and packs nothing.
fn planning(rig: &Rig) -> FeedOptions {
  FeedOptions {
    plan_only: true,
    ..rig.options(FeedMode::Stream, MaskSource::Host)
  }
}

/// The benchmarks `plan/epoch` and `pack/tiles`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the dataset cannot be made, a feed fails, or a tile does not pack whole.
pub(super) fn benchmarks(suite: &mut Suite, lazy: &mut LazyRig) -> Result<(), BenchError> {
  let packed = suite.sized(PACKED_STEPS, QUICK_PACKED_STEPS);

  suite.bench("plan/epoch", |b| {
    let rig = lazy.get(b.scratch())?;
    let mut feed = rig.feed(&planning(rig))?;

    // The plans of one epoch, counted: the unit of the rate. Draining recycles each plan's buffers.
    let steps = drain(&mut feed)?;

    check(steps > 0, "an epoch holds a step")?;
    b.throughput_items(steps);

    b.try_iter(|| drain(&mut feed))
  })?;

  suite.bench("pack/tiles", |b| {
    let rig = lazy.get(b.scratch())?;
    let mut feed = rig.feed(&planning(rig))?;

    let plans = (0..packed)
      .map(|_| next_plan(&mut feed))
      .collect::<Result<Vec<Arc<StepPlan>>, _>>()?;

    let mut batch = Batch::default();
    let channels = rig.frame.channels().len() as u64;

    // The bytes of samples the tiles hold before padding: what a step has to read.
    let bytes: u64 = plans
      .iter()
      .flat_map(|plan| plan.tiles.iter())
      .flat_map(|tile| tile.len.iter())
      .map(|&rows| u64::from(rows) * channels * 4)
      .sum();

    check(bytes > 0, "the tiles hold samples")?;
    b.throughput_bytes(bytes);

    // Each tile's real rows, found before the clock: the stream worker is handed them and does not look for them.
    let tiles: Vec<Vec<u32>> = plans
      .iter()
      .flat_map(|plan| plan.tiles.iter())
      .map(|tile| tile.epochs.iter().copied().filter(|&row| row != UNSET).collect())
      .collect();

    b.try_iter(|| {
      let mut windows = 0;

      for real in &tiles {
        rig.frame.pack(real, None, &mut batch)?;
        check(batch.len() == real.len(), "every real window of a tile is packed")?;

        windows += real.len();
      }

      Ok(windows)
    })
  })
}

/// Takes every plan of the feed's current epoch and gives each back; returns how many there were.
///
/// # Errors
///
/// [`BenchError::Other`] when the feed fails.
fn drain(feed: &mut Feed) -> Result<u64, BenchError> {
  let mut steps = 0;

  while let Some(plan) = feed.next_plan().map_err(BenchError::other)? {
    steps += 1;
    feed.recycle(plan);
  }

  Ok(steps)
}
