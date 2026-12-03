//! A step of [`ContrastiveFit`]: the next batch of its feed, and one forward and backward pass over it, its batch or
//! its chunks and its loss masks made by the feed's worker, or here.

use std::sync::Arc;

use the_nn::batch::DeviceBatch;
use the_nn::model::{Input, Mode};
use the_store::Cancel;

use super::embed::{Layout, encode, encode_slots};
use super::feeding::{next_plan, next_step};
use super::words::word_plan;
use super::{ContrastiveError, ContrastiveFit};
use crate::error::TrainError;
use crate::feed::{FedStep, StepPlan};
use crate::objective::StepMasks;
use crate::optim::{StepGradients, cached_gradients, gradients_of};

/// The next step of a feed: its batch (none when the worker only plans) and its plan.
pub(super) type Step = (Option<DeviceBatch>, Arc<StepPlan>);

/// What a pass does with its gradients.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pass {
  /// The stepper's share of the update: a training step.
  Step,
  /// Nothing: the gradients are handed back, and no optimiser state moves.
  Warm,
}

impl ContrastiveFit {
  /// The next step of the feed: its batch (none when the worker only plans: under `GradCache`, for the
  /// windowed model, and while warming) and its plan. Past the end of an epoch when `past_epoch`; else `None`
  /// at its end. `cancel` reaches the feed's start.
  ///
  /// # Errors
  ///
  /// The feed's errors.
  pub(super) fn next_batch(&mut self, past_epoch: bool, cancel: &Cancel) -> Result<Option<Step>, TrainError> {
    let planned = self.options.plan_only;
    let feed = self.feed(cancel)?;

    Ok(match (planned, past_epoch) {
      (true, true) => Some((None, next_plan(feed)?)),
      (true, false) => feed.next_plan()?.map(|plan| (None, plan)),
      (false, true) => {
        let (batch, plan) = next_step(feed)?;
        Some((Some(batch), plan))
      }
      (false, false) => feed.next()?.map(|(batch, plan)| (Some(batch), plan)),
    })
  }

  /// One forward and backward pass over `step`: for [`Pass::Step`], the stepper's share of the update; for
  /// [`Pass::Warm`], nothing but the gradients, handed back so the caller decides when they are dropped. The step's
  /// loss masks are built here; a step with no batch is packed here a chunk at a time under `GradCache`, and the
  /// windowed model lays it out from its plan.
  ///
  /// # Errors
  ///
  /// The errors of the feed, the loss masks and the model.
  pub(super) fn pass(&mut self, (batch, plan): Step, pass: Pass) -> Result<Option<StepGradients>, TrainError> {
    let masks = StepMasks::new(&plan, self.compute.device())?;
    let chunks = match &batch {
      None if self.chunk > 0 => {
        let feed = self.feed.as_mut().ok_or(ContrastiveError::Taken)?;

        // The worker only planned this step; each chunk is packed and uploaded here, once.
        feed.chunks_of(&plan, self.chunk)?
      }
      _ => Vec::new(),
    };

    self.pass_fed(
      FedStep {
        batch,
        chunks,
        masks: Some(masks),
        plan,
      },
      pass,
    )
  }

  /// One forward and backward pass over a step as the feed made it ([`Feed::next_fed`](crate::feed::Feed::next_fed)):
  /// its batch, or its `GradCache` chunks, with its loss masks (built here when the feed did not). As
  /// [`pass`](Self::pass) otherwise.
  ///
  /// # Errors
  ///
  /// The errors of the loss masks and the model.
  pub(super) fn pass_fed(&mut self, step: FedStep, pass: Pass) -> Result<Option<StepGradients>, TrainError> {
    let FedStep {
      batch,
      chunks,
      masks,
      plan,
    } = step;
    let (update, total) = (self.done, self.schedule.total);

    if let Some(targets) = self.words.clone() {
      return self.pass_words(&plan, &targets, pass);
    }

    let masks = match masks {
      Some(masks) => masks,
      None => StepMasks::new(&plan, self.compute.device())?,
    };
    let texts = masks.texts(&self.texts);
    let model = self.model.take().ok_or(ContrastiveError::Taken)?;
    let objective = self.objective.take().ok_or(ContrastiveError::Taken)?;
    let mut gradients = None;

    let (model, objective) = if chunks.is_empty() {
      let feed = self.feed.as_ref().ok_or(ContrastiveError::Taken)?;
      let mut layout = Layout {
        windowed: self.windowed.as_mut(),
        ladder: &self.options.ladder,
        seed: self.seed,
        compute: &self.compute,
        words: false,
      };
      let z = encode(
        &model,
        feed,
        (batch.as_ref(), &plan),
        &self.fit,
        &mut layout,
        Mode::Train,
      )?;
      let terms = objective.forward(z, texts, &masks);

      match pass {
        Pass::Step => self.stepper.step(model, objective, terms, update, total),
        Pass::Warm => {
          gradients = Some(gradients_of(&terms.total, &model, &objective));

          (model, objective)
        }
      }
    } else {
      let inputs: Vec<Input<'_>> = chunks.iter().map(Input::from).collect();

      match pass {
        Pass::Step => self
          .stepper
          .grad_cache(model, objective, &inputs, &self.fit, &texts, &masks, (update, total)),
        Pass::Warm => {
          gradients = Some(cached_gradients(&model, &objective, &inputs, &self.fit, &texts, &masks).0);

          (model, objective)
        }
      }
    };

    self.model = Some(model);
    self.objective = Some(objective);

    if let Some(feed) = self.feed.as_mut() {
      feed.recycle(plan);
    }

    Ok(gradients)
  }

  /// [`pass_fed`](Self::pass_fed) for word readings: every slot of the step's sentences a reading, scored against its
  /// own word's row of the word table (`targets`, by epoch row) among the step's words ([`word_plan`]).
  ///
  /// # Errors
  ///
  /// The errors of the windowed layout, the loss masks and the model.
  fn pass_words(
    &mut self,
    plan: &Arc<StepPlan>,
    targets: &[u32],
    pass: Pass,
  ) -> Result<Option<StepGradients>, TrainError> {
    let (update, total) = (self.done, self.schedule.total);
    let model = self.model.take().ok_or(ContrastiveError::Taken)?;
    let objective = self.objective.take().ok_or(ContrastiveError::Taken)?;
    let feed = self.feed.as_ref().ok_or(ContrastiveError::Taken)?;
    let mut layout = Layout {
      windowed: self.windowed.as_mut(),
      ladder: &self.options.ladder,
      seed: self.seed,
      compute: &self.compute,
      words: true,
    };

    let (z, chosen) = encode_slots(&model, feed, plan, &self.fit, &mut layout, Mode::Train)?;
    let slots = word_plan(feed.source().frame(), &chosen, targets, &self.options.loss);
    let masks = StepMasks::new(&slots, self.compute.device())?;
    let terms = objective.forward(z, masks.texts(&self.texts), &masks);
    let mut gradients = None;

    let (model, objective) = match pass {
      Pass::Step => self.stepper.step(model, objective, terms, update, total),
      Pass::Warm => {
        gradients = Some(gradients_of(&terms.total, &model, &objective));

        (model, objective)
      }
    };

    self.model = Some(model);
    self.objective = Some(objective);

    if let Some(feed) = self.feed.as_mut() {
      feed.recycle(Arc::clone(plan));
    }

    Ok(gradients)
  }
}
