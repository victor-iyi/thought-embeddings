//! The rows that count the training step's sync points with lagged reads, and what an early read does on the device.

use std::cell::Cell;
use std::rc::Rc;

use the::compute::Backend;
use the::train::feed::FeedMode;
use the::train::optim::ring::SyncPoints;
use the_train::testing::read_probe;

use super::Shared;
use super::direct::Direct;
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::feed::rig::SEED;

/// Updates before the clock, so the first step's allocations and compiles are behind it.
const WARM_UPDATES: u64 = 3;

/// Updates of `drain/sync-points-per-100/lagged`, a lagged drain after each tenth.
const DRAIN_UPDATES: u64 = 100;

/// The same in a quick run.
const QUICK_DRAIN_UPDATES: u64 = 10;

/// Updates between two lagged drains: the recipe default `log_every`.
const LOG_EVERY: u64 = 10;

/// Updates a lagged drain leaves queued.
const LAG: usize = 2;

/// The benchmarks of lagged scalar reads.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a step fails, or a drain counts other sync points than it should.
pub(super) fn benchmarks(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  let updates = suite.sized(DRAIN_UPDATES, QUICK_DRAIN_UPDATES);

  suite.bench("drain/sync-points-per-100/lagged", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let mut run = Direct::new(rig, SEED, FeedMode::Stream)?;
    let seen = Rc::new(Cell::new(SyncPoints::default()));

    run.lag(LAG)?;
    run.log_every(LOG_EVERY);

    for _ in 0..WARM_UPDATES {
      run.update()?;
    }

    run.settle()?;

    let (full, lagged, pending) = (Rc::clone(&seen), Rc::clone(&seen), Rc::clone(&seen));

    b.throughput_items(updates);
    b.ops("full sync points", move || full.get().full);
    b.ops("lagged sync points", move || lagged.get().lagged);
    b.ops("pending at first poll", move || pending.get().pending);

    // A lagged drain every tenth update, then one full drain: the run's log as a seal sees it.
    b.try_iter(|| {
      let before = run.sync_points();

      for _ in 0..updates {
        run.update()?;
      }

      run.settle()?;

      let after = run.sync_points();
      seen.set(SyncPoints {
        full: after.full - before.full,
        lagged: after.lagged - before.lagged,
        pending: after.pending - before.pending,
      });

      check(
        after.full - before.full == 1 && after.lagged - before.lagged == updates / LOG_EVERY,
        "one full and one lagged sync point a tenth update",
      )
    })
  })?;

  suite.bench("read/older-entry-stall", |b| {
    let rig = shared.rig.get(b.scratch())?;

    if rig.compute.identity().id.backend != Backend::Flex {
      shared
        .notes
        .push("read: read/older-entry-stall ran on another backend than Flex".to_owned());
    }

    let probe = read_probe(rig.compute).map_err(BenchError::other)?;

    shared.notes.push(format!(
      "read: on {:?} an issued read {} at its first poll; resolving the older entry took {:?}, the newest {:?}",
      rig.compute.identity().id.backend,
      if probe.first_poll_ready {
        "was done"
      } else {
        "was pending"
      },
      probe.older,
      probe.newest
    ));

    b.try_iter(|| read_probe(rig.compute).map_err(BenchError::other))
  })
}
