//! [`FoldEmbedder`]: a model with fixed weights over every unit of a fold, embedding a batch of the recipe's size at a
//! time through a feed that only plans: what a finished run's loaded model and a plain model both embed with.

use std::sync::Arc;

use the_compute::Compute;
use the_nn::batch::{FitOp, FitTables};
use the_nn::model::Model;
use the_store::Cancel;
use the_view::Fitted;

use super::embed::{Layout, QueuedEmbedding, queue_units};
use super::{ContrastiveError, windowed_layout};
use crate::error::TrainError;
use crate::feed::windowed::WindowedHost;
use crate::feed::{Feed, FeedMode, FeedOptions, FeedSource};
use crate::guard::TrainFrame;
use crate::keys::RunSpec;
use crate::sampler::{Sampler, sampler};

/// A model over a fold's units, with the fit of that fold on the device and a feed started by the first embedding.
pub(crate) struct FoldEmbedder {
  /// The model, recording no graph.
  model: Model,
  /// The fit's tables, one row per class.
  tables: FitTables,
  /// The fit on the device.
  fit: FitOp,
  /// What a feed reads, and how.
  source: FeedSource,
  /// The sampler a feed is started with; nothing here trains, so its plan is never read past one step.
  sampler: Arc<dyn Sampler>,
  /// The feed's options.
  options: FeedOptions,
  /// The feed, started by the first embedding.
  feed: Option<Feed>,
  /// The windowed model's window and buffers.
  windowed: Option<(usize, WindowedHost)>,
  /// The seed the windowed model's windows are laid out with.
  seed: u64,
  /// The rows of one batch: the recipe's batch size.
  rows: usize,
  /// Whether a reading is a word (`view.unit = "word"`): `embed` then takes epoch rows, one vector per word.
  words: bool,
  /// The device.
  compute: Compute,
}

impl FoldEmbedder {
  /// `model` over `frame` (a fold, every unit readable) with `fitted`, batched and laid out as `spec`'s recipe and
  /// seed say, on `compute`.
  ///
  /// # Errors
  ///
  /// The errors of the feed's source, the sampler and the fit on the device.
  pub(crate) fn new(
    mut model: Model,
    frame: &Arc<TrainFrame>,
    fitted: Option<&Fitted>,
    spec: &RunSpec,
    compute: &Compute,
  ) -> Result<Self, TrainError> {
    let recipe = &spec.recipe;
    let source = FeedSource::new(Arc::clone(frame), fitted)?;
    let sampler = sampler(frame, &recipe.sampler, spec.seed)?;
    // Nothing trains here: the worker plans one step at most and packs none; the feed packs only the units an
    // embedding asks for.
    let options = FeedOptions {
      mode: FeedMode::Stream,
      prefetch: 0,
      plan_only: true,
      cancel: Cancel::new(),
      ..FeedOptions::from_recipe(recipe, spec.seed)
    };

    let tables = source.fit_tables().clone();
    super::words::set_subjects(&mut model, &source);
    let fit = FitOp::new(&tables, compute)?;

    Ok(Self {
      model,
      tables,
      fit,
      source,
      sampler,
      options,
      feed: None,
      windowed: windowed_layout(&recipe.model.config()),
      seed: spec.seed,
      rows: recipe.sampler.batch() as usize,
      words: recipe.view.unit().is_word(),
      compute: compute.clone(),
    })
  }

  /// The vectors of `units` (rows of the fold's units table), dropout off, `units.len()` rows of f32 in that order,
  /// a batch of the recipe's size at a time.
  ///
  /// # Errors
  ///
  /// [`TrainError::Cancelled`] when `cancel` fires between two batches; the feed's errors for a unit the fold does
  /// not hold; [`ContrastiveError::Read`] when a vector cannot be read back.
  pub(crate) fn embed(&mut self, units: &[u32], cancel: &Cancel) -> Result<Vec<f32>, TrainError> {
    self.embed_queued(units, cancel)?.resolve()
  }

  /// [`embed`](Self::embed) with the last group's read still on the device, for the caller to resolve.
  ///
  /// # Errors
  ///
  /// As [`embed`](Self::embed).
  pub(crate) fn embed_queued(&mut self, units: &[u32], cancel: &Cancel) -> Result<QueuedEmbedding, TrainError> {
    if self.feed.is_none() {
      let feed = Feed::start(
        self.source.clone(),
        Arc::clone(&self.sampler),
        (0, 0),
        &self.options,
        &self.compute,
      )?;

      self.feed = Some(feed);
    }

    let feed = self.feed.as_mut().ok_or(ContrastiveError::Taken)?;
    let mut layout = Layout {
      windowed: self.windowed.as_mut(),
      ladder: &self.options.ladder,
      seed: self.seed,
      compute: &self.compute,
      words: self.words,
    };

    queue_units(&self.model, feed, &self.fit, &mut layout, units, self.rows, cancel)
  }

  /// The model, recording no graph.
  pub(crate) const fn model(&self) -> &Model {
    &self.model
  }

  /// The fit's tables.
  pub(crate) const fn fit_tables(&self) -> &FitTables {
    &self.tables
  }
}
