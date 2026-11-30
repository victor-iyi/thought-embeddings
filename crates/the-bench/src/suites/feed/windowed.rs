//! The step thread's share of the windowed model's steps: each plan, its fixed windows (laid out ahead on the feed's
//! worker) uploaded.

use std::sync::Arc;

use the::train::feed::{Feed, FeedMode, FeedOptions, FeedSource, Ladder};
use the::train::guard::TrainFrame;
use the::train::recipe::Recipe;
use the::train::sampler::sampler;
use the::view::{Protocol, Split, View};
use the_train::testing::windowed_recipe;

use super::rig::SEED;
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::compute::device;

/// The dataset the windowed row reads, in its scratch store.
const READING: &str = "reading";

/// Times each subject of the reading cohort reads its sentences in a full run.
const REPEATS: usize = 4;

/// The same in a quick run.
const QUICK_REPEATS: usize = 1;

/// A fold of fixated words and the windowed recipe that trains on it, in a scratch store kept alive.
struct Words {
  /// Keeps the store alive.
  _store: crate::scratch::ScratchStore,
  /// The recipe: the windowed model at a test's sizes.
  recipe: Recipe,
  /// What training may see, its fit applied on the device.
  source: FeedSource,
  /// What the frame is trained on.
  frame: Arc<TrainFrame>,
}

impl Words {
  /// The reading cohort, `repeats` readings a sentence, written in `store` and folded as the windowed recipe says.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for a recipe, a fit or a frame that cannot be made.
  fn new(store: crate::scratch::ScratchStore, repeats: usize) -> Result<Self, BenchError> {
    the::view::testing::cap_reading_cohort(&store, READING, repeats)?;

    let recipe = windowed_recipe(&store, READING).map_err(BenchError::other)?;
    let view = View::open(&store, READING)?;
    let epochs = view.epochs(&recipe.epoch("eeg").map_err(BenchError::other)?)?;
    let masks = view.masks(&epochs, recipe.unit_kind())?;
    let splits = view.splits(&Split::new(Protocol::Loso, recipe.unit_kind()))?;
    let folded = view.frame(&epochs, &recipe.signal())?.fold(&masks, &splits, 0)?;
    let spec = recipe
      .fit_spec()
      .ok_or_else(|| BenchError::other("the recipe has no fit to apply"))?;
    let fitted = folded.fit(&spec)?;
    let frame = Arc::new(TrainFrame::new(folded, &splits).map_err(BenchError::other)?);
    let source = FeedSource::new(Arc::clone(&frame), Some(&fitted)).map_err(BenchError::other)?;

    Ok(Self {
      _store: store,
      recipe,
      source,
      frame,
    })
  }

  /// A feed that plans the recipe's steps, as a windowed run starts it.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for a sampler or a feed that cannot be made.
  fn feed(&self, compute: &the::compute::Compute) -> Result<Feed, BenchError> {
    let options = FeedOptions {
      plan_only: true,
      mode: FeedMode::Stream,
      ..FeedOptions::from_recipe(&self.recipe, SEED)
    };
    let sampler = sampler(&self.frame, &self.recipe.sampler, SEED).map_err(BenchError::other)?;

    Feed::start(self.source.clone(), sampler, (0, 0), &options, compute).map_err(BenchError::other)
  }

  /// The window and ladder of the recipe's windowed model.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] when the recipe does not train the windowed model.
  fn layout(&self) -> Result<(usize, Ladder), BenchError> {
    let the::nn::config::ModelConfig::Windowed(windowed) = self.recipe.model.config() else {
      return Err(BenchError::other("the recipe trains the windowed model"));
    };

    Ok((
      windowed.window as usize,
      FeedOptions::from_recipe(&self.recipe, SEED).ladder,
    ))
  }
}

/// The benchmark `windowed/step-thread`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the dataset cannot be made, a feed fails, an epoch holds no step, or a step was not
/// laid out on the feed's worker: the row times only the step thread's share, so a fallback to laying the windows
/// out here would time something else under the same name.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let compute = device::shared(suite)?;
  let repeats = suite.sized(REPEATS, QUICK_REPEATS);

  suite.bench("windowed/step-thread", |b| {
    let words = Words::new(b.scratch_store()?, repeats)?;
    let (window, ladder) = words.layout()?;

    // One epoch as a windowed run takes it on its step thread: each plan and its windows, uploaded.
    let epoch = || -> Result<u64, BenchError> {
      let mut feed = words.feed(compute)?;
      let mut steps = 0;

      while let Some(plan) = feed.next_plan().map_err(BenchError::other)? {
        // The windows the worker laid out ahead; a step it did not lay out fails the row.
        let fixed = feed.laid_out(&plan, window, &ladder, SEED);

        check(fixed.is_some(), "every step's windows laid out on the feed's worker")?;
        check(
          fixed.is_some_and(|fixed| fixed.rows == plan.rows()),
          "one reading a row",
        )?;
        steps += 1;
        feed.recycle(plan);
      }

      Ok(steps)
    };

    let steps = epoch()?;

    check(steps > 0, "an epoch holds a step")?;
    b.throughput_items(steps);

    b.try_iter(epoch)
  })
}
