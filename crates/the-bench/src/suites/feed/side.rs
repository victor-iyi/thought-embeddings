//! The rows that count a step's uploads with the packed side table, and the step thread's share of a chunked step.

use std::cell::Cell;
use std::rc::Rc;

use the::train::feed::{FeedMode, FeedOptions, FeedUploads, MaskSource};
use the::view::UNSET;

use super::rig::{LazyRig, SEED};
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Readings per `GradCache` chunk of `gradcache/pack-on-worker`.
const CHUNK: u32 = 2;

/// The benchmarks of the side table and of chunks packed on the worker.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a feed fails, or a step makes another count of side uploads than one.
pub(super) fn benchmarks(suite: &mut Suite, lazy: &mut LazyRig) -> Result<(), BenchError> {
  suite.bench("side-table/uploads-per-step", |b| {
    let rig = lazy.get(b.scratch())?;
    let options = FeedOptions {
      step_masks: true,
      seed: SEED,
      ..rig.options(FeedMode::Stream, MaskSource::Host)
    };
    let seen = Rc::new(Cell::new((0_u64, FeedUploads::default())));
    let (side, samples, masks) = (Rc::clone(&seen), Rc::clone(&seen), Rc::clone(&seen));

    b.ops("side uploads a step", move || side.get().1.side / side.get().0.max(1));
    b.ops("sample uploads a step", move || {
      samples.get().1.samples / samples.get().0.max(1)
    });
    b.ops("host mask uploads a step", move || {
      masks.get().1.masks / masks.get().0.max(1)
    });

    // One epoch of steps as the device thread receives them, loss masks included.
    b.try_iter(|| {
      let mut feed = rig.feed(&options)?;
      let mut steps = 0;

      while feed.next_fed().map_err(BenchError::other)?.is_some() {
        steps += 1;
      }

      let uploads = feed.uploads();
      seen.set((steps, uploads));

      check(
        uploads.side == steps && uploads.constants == 1,
        "one side upload a step, one log table",
      )
    })
  })?;

  suite.bench("gradcache/pack-on-worker", |b| {
    let rig = lazy.get(b.scratch())?;
    let options = FeedOptions {
      chunk: CHUNK,
      step_masks: true,
      seed: SEED,
      ..rig.options(FeedMode::Stream, MaskSource::Device)
    };

    // The step thread's share of an epoch of chunked steps: receive, upload the side table and the samples, cut.
    b.try_iter(|| {
      let mut feed = rig.feed(&options)?;
      let mut chunks = 0;

      while let Some(step) = feed.next_fed().map_err(BenchError::other)? {
        let real = step.plan.units.iter().filter(|&&unit| unit != UNSET).count();

        check(
          step.batch.is_none() && !step.chunks.is_empty() && real > 0,
          "a cut step comes as chunks",
        )?;
        chunks += step.chunks.len();
      }

      Ok(chunks)
    })
  })
}
