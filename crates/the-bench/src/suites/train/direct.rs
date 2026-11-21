//! A training step written by hand over the same modules a run is built from: the feed, the model, the objective and
//! the optimiser, with no recipe, parts, program or lifecycle between them.

use std::sync::Arc;

use the::compute::Compute;
use the::compute::burn::tensor::Tensor;
use the::nn::batch::FitOp;
use the::nn::dropout::Mode;
use the::nn::model::Model;
use the::nn::weights::{digest, from_bpk, to_bpk};
use the::store::Key;
use the::train::feed::{Feed, FeedMode, MaskSource, StepPlan};
use the::train::objective::{Objective, StepMasks};
use the::train::optim::Stepper;
use the::train::optim::ring::SyncPoints;
use the::train::parts::OptimPart;

use crate::error::BenchError;
use crate::suites::compute::device::sync;
use crate::suites::feed::rig::{Rig, next};

/// The modules of a run, stepped one update at a time.
pub(super) struct Direct<'r> {
  /// What the modules were made from.
  rig: &'r Rig,
  /// The model; out only while a step holds it.
  model: Option<Model>,
  /// The objective; out only while a step holds it.
  objective: Option<Objective>,
  /// The optimiser.
  stepper: Stepper,
  /// The feed, its steps the run's batches in order.
  feed: Feed,
  /// The fit on the device.
  fit: FitOp,
  /// The text vector of every stimulus.
  texts: Tensor<2>,
  /// Batches an update reads.
  accumulate: u64,
  /// Updates done.
  done: u64,
  /// Updates the schedule spans.
  total: u64,
  /// Updates between two reads of the scalar ring.
  log_every: u64,
}

impl<'r> Direct<'r> {
  /// The modules of the rig's recipe under `seed`, its feed in `mode` reading from the first batch.
  ///
  /// The model is written to its weights format and read back, as a run's is, so its parameters carry the ids every
  /// state will.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for a model, objective, optimiser or feed that cannot be made.
  pub(super) fn new(rig: &'r Rig, seed: u64, mode: FeedMode) -> Result<Self, BenchError> {
    let recipe = &rig.recipe;
    let OptimPart::Adamw(adamw) = &recipe.optim;

    let built = rig.model(seed)?;
    let bytes = to_bpk(&built).map_err(BenchError::other)?;
    let (model, _) = from_bpk(built, &bytes, rig.compute).map_err(BenchError::other)?;

    let objective = Objective::new(&recipe.loss, rig.compute).map_err(BenchError::other)?;
    let stepper =
      Stepper::new(&recipe.optim, &recipe.schedule, rig.compute, recipe.exec.log_every).map_err(BenchError::other)?;

    let options = rig.options(mode, MaskSource::Host);
    let options = the::train::feed::FeedOptions { seed, ..options };
    let feed = rig.feed(&options)?;
    let fit = rig.fit(&feed)?;

    Ok(Self {
      rig,
      model: Some(model),
      objective: Some(objective),
      stepper,
      feed,
      fit,
      texts: rig.texts(),
      accumulate: u64::from(adamw.accumulate).max(1),
      done: 0,
      total: rig.sampler(seed)?.total(u64::from(recipe.budget.epochs)) / u64::from(adamw.accumulate).max(1),
      log_every: u64::from(recipe.exec.log_every.max(1)),
    })
  }

  /// Leaves `lag` updates queued at each read of the scalar ring: the stepper made again, before any update.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for an optimiser that cannot be made.
  pub(super) fn lag(&mut self, lag: usize) -> Result<(), BenchError> {
    let recipe = &self.rig.recipe;

    self.stepper = Stepper::new(&recipe.optim, &recipe.schedule, self.rig.compute, recipe.exec.log_every)
      .map_err(BenchError::other)?
      .with_lag(lag);

    Ok(())
  }

  /// The sync points the stepper has made so far.
  pub(super) fn sync_points(&self) -> SyncPoints {
    self.stepper.sync_points()
  }

  /// Reads the scalar ring after every `every` updates instead of the recipe's cadence; 0 counts as 1.
  pub(super) fn log_every(&mut self, every: u64) {
    self.log_every = every.max(1);
  }

  /// Updates done.
  pub(super) const fn done(&self) -> u64 {
    self.done
  }

  /// Updates the schedule spans.
  pub(super) const fn total(&self) -> u64 {
    self.total
  }

  /// The model.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] when a failed step left it out.
  pub(super) fn model(&self) -> Result<&Model, BenchError> {
    self
      .model
      .as_ref()
      .ok_or_else(|| BenchError::other("the model is out of the modules"))
  }

  /// The objective.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] when a failed step left it out.
  pub(super) fn objective(&self) -> Result<&Objective, BenchError> {
    self
      .objective
      .as_ref()
      .ok_or_else(|| BenchError::other("the objective is out of the modules"))
  }

  /// The optimiser.
  pub(super) const fn stepper(&self) -> &Stepper {
    &self.stepper
  }

  /// One update: `accumulate` batches, the last of which steps the optimiser; the scalar ring is read every
  /// `log_every` updates, leaving the stepper's lag queued (none unless [`Direct::lag`] set one).
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for a feed or a device that fails.
  pub(super) fn update(&mut self) -> Result<(), BenchError> {
    for _ in 0..self.accumulate {
      let (batch, plan) = next(&mut self.feed)?;

      self.batch(&batch, &plan)?;
      self.feed.recycle(plan);
    }

    self.done += 1;

    if self.done.is_multiple_of(self.log_every) {
      self.stepper.drain_lagged().map_err(BenchError::other)?;
    }

    Ok(())
  }

  /// The loss of one batch and its optimiser step.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for loss masks that do not build.
  fn batch(&mut self, batch: &the::nn::batch::DeviceBatch, plan: &Arc<StepPlan>) -> Result<(), BenchError> {
    let device = self.rig.compute.device();
    let masks = StepMasks::new(plan, device).map_err(BenchError::other)?;
    let texts = masks.texts(&self.texts);

    let model = self
      .model
      .take()
      .ok_or_else(|| BenchError::other("the model is out of the modules"))?;
    let objective = self
      .objective
      .take()
      .ok_or_else(|| BenchError::other("the objective is out of the modules"))?;

    let z = model.encode(batch, &self.fit, Mode::Train);
    let terms = objective.forward(z, texts, &masks);
    let (model, objective) = self.stepper.step(model, objective, terms, self.done, self.total);

    self.model = Some(model);
    self.objective = Some(objective);

    Ok(())
  }

  /// Waits for the device, then reads the scalar ring: what ends a run's last slice.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] for a device or a read that fails.
  pub(super) fn settle(&mut self) -> Result<(), BenchError> {
    sync(self.rig.compute)?;
    self.stepper.drain().map_err(BenchError::other)?;

    Ok(())
  }

  /// The weights digest of the model: what a run's state records.
  ///
  /// # Errors
  ///
  /// [`BenchError::Other`] when a tensor cannot be read back.
  pub(super) fn weights(&self) -> Result<Key, BenchError> {
    digest(self.model()?).map_err(BenchError::other)
  }

  /// The device.
  pub(super) fn compute(&self) -> &Compute {
    self.rig.compute
  }
}
