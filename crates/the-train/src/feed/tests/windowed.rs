//! The windowed layout built ahead, on the feed's worker for a run's steps and on its pool for one-off batches, is
//! the layout built on the step thread, byte for byte; a step laid out for another layout is never handed out.
//!
//! # Examples
//!
//! ```text
//! cargo test -p the-train --lib feed::tests::windowed
//! ```

use std::sync::Arc;

use the_nn::windowed::WindowedBatch;
use the_store::Store;
use the_view::{Batch, Protocol, Split, UNSET, View, testing};

use super::support::{Result, SEED, same};
use crate::feed::windowed::WindowedHost;
use crate::feed::{Feed, FeedMode, FeedOptions, FeedSource, StepPlan};
use crate::guard::TrainFrame;
use crate::recipe::Recipe;
use crate::sampler::{Sampler, sampler};
use crate::testing::{WINDOWED_WINDOW, test_compute, windowed_recipe};

/// A fold of the reading cohort's fixated words under the windowed recipe, with the store's folder kept alive.
struct Words {
  /// Keeps the store's folder alive.
  _root: tempfile::TempDir,
  /// The windowed recipe.
  recipe: Recipe,
  /// What the feed reads.
  source: FeedSource,
  /// The fold's sampler.
  sampler: Arc<dyn Sampler>,
}

/// Fold 0 of the reading cohort, its z-score fitted, framed as the windowed recipe says.
fn words() -> Result<Words> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::cap_reading_cohort(&store, "reading", 1)?;

  let recipe = windowed_recipe(&store, "reading")?;
  let view = View::open(&store, "reading")?;
  let epochs = view.epochs(&recipe.epoch("eeg")?)?;
  let masks = view.masks(&epochs, recipe.unit_kind())?;
  let splits = view.splits(&Split::new(Protocol::Loso, recipe.unit_kind()))?;
  let folded = view.frame(&epochs, &recipe.signal())?.fold(&masks, &splits, 0)?;
  let fitted = folded.fit(&recipe.fit_spec().ok_or("the recipe fits a z-score")?)?;
  let frame = Arc::new(TrainFrame::new(folded, &splits)?);
  let sampler = sampler(&frame, &recipe.sampler, SEED)?;
  let source = FeedSource::new(frame, Some(&fitted))?;

  Ok(Words {
    _root: root,
    recipe,
    source,
    sampler,
  })
}

/// The options a windowed run starts its feed with: it only plans, and its worker lays the windows out.
fn planning(recipe: &Recipe, prefetch: u32, threads: u32) -> FeedOptions {
  FeedOptions {
    plan_only: true,
    mode: FeedMode::Stream,
    prefetch,
    threads,
    ..FeedOptions::from_recipe(recipe, SEED)
  }
}

/// `plan` laid out and uploaded on the calling thread, on a pool of `threads` threads.
fn here(source: &FeedSource, plan: &StepPlan, options: &FeedOptions, threads: usize) -> Result<WindowedBatch> {
  let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
  let mut host = WindowedHost::default();

  pool.install(|| host.build(source, plan, WINDOWED_WINDOW as usize, &options.ladder))?;

  Ok(host.upload(plan, SEED, &test_compute()?))
}

/// Epochs a test reads: the reading cohort's fold is a step or two an epoch, so several cycle the worker's ring.
const EPOCHS: usize = 5;

/// Asserts that two windowed batches hold the same tensors and the same fields.
fn same_batch(what: &str, a: WindowedBatch, b: WindowedBatch) {
  assert_eq!(
    (a.rows, a.words, a.update, a.seed),
    (b.rows, b.words, b.update, b.seed),
    "{what}: the batch's fields"
  );

  same(&format!("{what}: samples"), a.samples, b.samples);
  same(&format!("{what}: valid"), a.valid, b.valid);
  same(&format!("{what}: class"), a.class, b.class);
  same(&format!("{what}: window keys"), a.window_keys, b.window_keys);
  same(&format!("{what}: slots"), a.slots, b.slots);
  same(&format!("{what}: fixated"), a.fixated, b.fixated);
  same(&format!("{what}: keys"), a.keys, b.keys);
}

#[test]
fn a_windowed_step_laid_out_ahead_is_the_step_laid_out_here() -> Result<()> {
  let words = words()?;
  let compute = test_compute()?;
  let window = WINDOWED_WINDOW as usize;

  for threads in [1, 3] {
    let options = planning(&words.recipe, 2, threads);
    let mut feed = Feed::start(
      words.source.clone(),
      Arc::clone(&words.sampler),
      (0, 0),
      &options,
      &compute,
    )?;
    let mut steps = 0;

    for _ in 0..EPOCHS {
      while let Some(plan) = feed.next_plan()? {
        let ahead = feed
          .laid_out(&plan, window, &options.ladder, SEED)
          .ok_or("the worker laid the step out")?;

        assert!(
          feed.laid_out(&plan, window, &options.ladder, SEED).is_none(),
          "a step's windows are handed out once"
        );

        same_batch(
          &format!("step {steps} on {threads} threads"),
          ahead,
          here(&words.source, &plan, &options, 1)?,
        );
        feed.recycle(plan);
        steps += 1;
      }
    }

    assert!(steps >= EPOCHS, "every epoch holds a step");
  }

  Ok(())
}

#[test]
fn a_step_laid_out_for_another_layout_or_never_taken_is_not_handed_out() -> Result<()> {
  let words = words()?;
  let compute = test_compute()?;
  let window = WINDOWED_WINDOW as usize;
  let options = planning(&words.recipe, 1, 2);
  let mut feed = Feed::start(
    words.source.clone(),
    Arc::clone(&words.sampler),
    (0, 0),
    &options,
    &compute,
  )?;
  let mut steps = 0;
  let mut stale: Option<Arc<StepPlan>> = None;

  // Several epochs, no step taken: each goes back to the worker's ring, which never runs dry.
  for _ in 0..EPOCHS {
    while let Some(plan) = feed.next_plan()? {
      assert!(
        feed.laid_out(&plan, window + 1, &options.ladder, SEED).is_none(),
        "another window"
      );

      // The step before, never taken, asked for with its own window once the next one arrived.
      if let Some(before) = stale.take() {
        assert!(
          feed.laid_out(&before, window, &options.ladder, SEED).is_none(),
          "a step never taken is not handed out after the next"
        );
        feed.recycle(before);
      }

      stale = Some(plan);
      steps += 1;
    }
  }

  if let Some(before) = stale {
    feed.recycle(before);
  }

  assert!(steps > 3, "more steps than slots went through a ring of three");

  // A feed that builds nothing ahead lays nothing out either: its steps are laid out on the step thread.
  let mut none = Feed::start(
    words.source.clone(),
    Arc::clone(&words.sampler),
    (0, 0),
    &planning(&words.recipe, 0, 2),
    &compute,
  )?;
  let plan = none.next_plan()?.ok_or("the epoch has a step")?;

  assert!(
    none.laid_out(&plan, window, &options.ladder, SEED).is_none(),
    "prefetch 0"
  );

  Ok(())
}

#[test]
fn a_windowed_batch_packed_ahead_is_the_batch_laid_out_here() -> Result<()> {
  let words = words()?;
  let compute = test_compute()?;
  let window = WINDOWED_WINDOW as usize;
  let options = planning(&words.recipe, 0, 3);
  let mut feed = Feed::start(
    words.source.clone(),
    Arc::clone(&words.sampler),
    (0, 0),
    &options,
    &compute,
  )?;
  let units: Vec<u32> = words.sampler.plan(0).batches().flatten().copied().collect();

  for rows in [1, 3, 8] {
    for chunk in units.chunks(rows).take(4) {
      feed.pack_windows_ahead(chunk, window, &options.ladder)?;
      let (ahead, ahead_plan) = feed.take_windows_ahead(SEED)?;
      let plan = feed.plan_of(chunk)?;

      assert_eq!(*ahead_plan, *plan, "the same plan");
      same_batch(
        &format!("{} units", chunk.len()),
        ahead,
        here(&words.source, &plan, &options, 1)?,
      );
    }
  }

  // A windowed batch is not taken as tiles, and a batch forgotten is gone.
  feed.pack_windows_ahead(&units[..1], window, &options.ladder)?;
  assert!(feed.take_ahead().is_err(), "a windowed batch has no tiles");

  feed.pack_windows_ahead(&units[..1], window, &options.ladder)?;
  feed.forget_ahead()?;
  assert!(feed.take_windows_ahead(SEED).is_err(), "a forgotten batch is gone");

  Ok(())
}

/// Bytes of the samples and validity a pack of the epochs `host` copied its windows from holds, packed here.
fn packed_bytes(source: &FeedSource, host: &WindowedHost) -> Result<usize> {
  let rows: Vec<u32> = host.window_keys.iter().copied().filter(|&row| row != UNSET).collect();
  let mut batch = Batch::default();

  source.frame().frame().pack(&rows, None, &mut batch)?;

  Ok(size_of_val(batch.samples()) + batch.valid().len())
}

#[test]
fn the_windowed_ring_counts_its_packing_buffers() -> Result<()> {
  let words = words()?;
  let compute = test_compute()?;
  let window = WINDOWED_WINDOW as usize;
  let options = planning(&words.recipe, 1, 2);
  let mut feed = Feed::start(
    words.source.clone(),
    Arc::clone(&words.sampler),
    (0, 0),
    &options,
    &compute,
  )?;
  let mut host = WindowedHost::default();
  let mut steps = 0;

  for _ in 0..EPOCHS {
    while let Some(plan) = feed.next_plan()? {
      host.build(&words.source, &plan, window, &options.ladder)?;

      let packed = packed_bytes(&words.source, &host)?;
      let windows = size_of_val(host.samples.as_slice()) + host.valid.len();

      // The slot just received holds this step's windows, and the whole epochs they were copied from.
      assert!(
        feed.ring_bytes() >= packed + windows,
        "step {steps}: the ring counts {} bytes, under the {packed} packed and {windows} laid out",
        feed.ring_bytes()
      );

      drop(host.upload(&plan, SEED, &compute));
      drop(feed.laid_out(&plan, window, &options.ladder, SEED));

      // Uploaded, the windows are gone; the packing buffer stays for the next step.
      assert!(
        host.capacity() >= packed,
        "step {steps}: {} bytes counted after the upload, under the {packed} the packing buffer holds",
        host.capacity()
      );

      feed.recycle(plan);
      steps += 1;
    }
  }

  assert!(steps > 3, "more steps than slots went through the ring");

  Ok(())
}
