//! [`FedStep`]: a step as the device thread receives it, made from the slot the worker filled: its side table
//! uploaded once and cut into its loss masks, then its batch or each of its `GradCache` chunks.

use std::sync::Arc;

use burn::tensor::Tensor;
use the_nn::batch::DeviceBatch;

use super::Feed;
use crate::error::TrainError;
use crate::feed::FeedError;
use crate::feed::assemble::{Samples, assemble};
use crate::feed::host::HostStep;
use crate::feed::job::Message;
use crate::feed::plan::StepPlan;
use crate::feed::side::ln_table;
use crate::objective::StepMasks;

/// A step as the device thread receives it: its batch or its `GradCache` chunks, its loss masks, and its plan.
#[derive(Debug)]
pub struct FedStep {
  /// The step's batch; `None` when it is cut into chunks, or when the feed only plans.
  pub batch: Option<DeviceBatch>,
  /// The step's `GradCache` chunks, in order: consecutive readings, each padded to the chunk; empty unless the feed
  /// cuts steps ([`FeedOptions::chunk`](crate::feed::FeedOptions::chunk)).
  pub chunks: Vec<DeviceBatch>,
  /// The step's loss masks, when the feed builds them
  /// ([`FeedOptions::step_masks`](crate::feed::FeedOptions::step_masks)).
  pub masks: Option<StepMasks>,
  /// The step's plan.
  pub plan: Arc<StepPlan>,
}

impl Feed {
  /// The next step as the worker made it, or `None` at the end of the epoch (the call after it starts the next one):
  /// its batch, or its `GradCache` chunks when the feed cuts its steps, and its loss masks when the feed builds them.
  /// Every integer table of the step arrives in one upload, cut on the device. Called on the device thread.
  ///
  /// # Errors
  ///
  /// The worker's error, which stops it (a plan whose loss masks cannot be built fails as [`StepMasks::new`] does);
  /// [`FeedError::Stopped`] once it has stopped.
  pub fn next_fed(&mut self) -> Result<Option<FedStep>, TrainError> {
    let channels = self.channels.as_ref().ok_or(FeedError::Stopped)?;
    let message = channels.ready.recv().map_err(|_| FeedError::Stopped)?;

    match message {
      Message::Step(mut slot, plan, scratch_bytes) => {
        self.refused += u64::from(plan.refused);
        self.scratch_bytes = scratch_bytes;

        let fed = self.fed(&mut slot, *plan);

        if let Some(bytes) = self.slots.get_mut(slot.id) {
          *bytes = slot.capacity();
        }

        // The worker may have stopped after sending; the slot is then dropped here.
        if let Some(channels) = self.channels.as_ref() {
          let _ = channels.free.try_send(slot);
        }

        fed.map(Some)
      }
      Message::End => Ok(None),
      Message::Failed(error) => Err(error),
    }
  }

  /// The device side of a step the worker filled `slot` with: its side table uploaded once and cut into the loss
  /// masks, then the batch or each chunk.
  ///
  /// # Errors
  ///
  /// The errors of cutting the side table and of uploading host masks.
  ///
  /// # Panics
  ///
  /// In debug builds, off the feed's step thread.
  ///
  /// # Examples
  ///
  /// [`next_fed`](Self::next_fed) runs it for every step; the test `a_step_uploaded_off_the_step_thread_is_caught`
  /// in `feed::tests::thread` shows the panic.
  fn fed(&mut self, slot: &mut HostStep, plan: StepPlan) -> Result<FedStep, TrainError> {
    self.owner.check("Feed::next_fed");

    let width = self.source.frame().channels().len();
    let device = self.compute.device().clone();
    let mut step = FedStep {
      batch: None,
      chunks: Vec::new(),
      masks: None,
      plan: Arc::new(plan),
    };
    let Some(mut side) = slot.side.upload(&device) else {
      return Ok(step);
    };
    self.uploads.side += 1;

    if let Some(tables) = slot.loss.take() {
      let tensors = side.masks(tables.rows, tables.texts)?;

      step.masks = Some(StepMasks::from_tables(tables, tensors, self.ln_table()));
    }

    if self.plan_only {
      return Ok(step);
    }

    let HostStep {
      tiles,
      masks: host,
      chunks,
      used,
      ..
    } = slot;

    if *used > 0 {
      step.chunks.reserve(*used);

      for chunk in &mut chunks[..*used] {
        let samples = match self.arena.as_deref() {
          Some(arena) => Samples::Resident(arena),
          None => Samples::Stream(&mut chunk.tiles),
        };

        step.chunks.push(assemble(
          &chunk.plan,
          samples,
          None,
          &mut side,
          (self.seed, width),
          &self.compute,
          &mut self.uploads,
        )?);
      }

      return Ok(step);
    }

    let samples = match self.arena.as_deref() {
      Some(arena) => Samples::Resident(arena),
      None => Samples::Stream(tiles),
    };
    step.batch = Some(assemble(
      &step.plan,
      samples,
      self.host_masks.then_some(host),
      &mut side,
      (self.seed, width),
      &self.compute,
      &mut self.uploads,
    )?);

    Ok(step)
  }

  /// The log table of the loss masks' offsets, uploaded at its first use.
  fn ln_table(&mut self) -> &Tensor<1> {
    if self.ln_table.is_none() {
      self.uploads.constants += 1;
    }

    self
      .ln_table
      .get_or_insert_with(|| ln_table(self.most, self.compute.device()))
  }
}
