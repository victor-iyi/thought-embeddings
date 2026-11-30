//! One-off batches of a [`Feed`], made on the calling thread with the worker's pool: for evaluation, for a chunk of a
//! step `GradCache` cuts, and for a caller that lays the readings out itself.

use std::sync::Arc;

use the_nn::batch::DeviceBatch;

use super::Feed;
use crate::error::TrainError;
use crate::feed::FeedError;
use crate::feed::assemble::{Samples, assemble};
use crate::feed::host::HostStep;
use crate::feed::plan::StepPlan;
use crate::feed::side::real_units;
use crate::feed::thread::feed_side;

impl Feed {
  /// A one-off batch of `units` for evaluation (dropout off: the masks are left to the device and never drawn),
  /// through the same tiles, on the calling thread with the worker's pool.
  ///
  /// # Errors
  ///
  /// [`GuardError::Role`](crate::guard::GuardError::Role) for a unit that is not a training or validation unit; the
  /// errors of packing and uploading.
  pub fn batch_of(&mut self, units: &[u32]) -> Result<(DeviceBatch, Arc<StepPlan>), TrainError> {
    self.batch_padded(units, units.len())
  }

  /// [`batch_of`](Self::batch_of) padded with empty readings up to `rows`: the last chunk of a short step that
  /// `GradCache` cuts, whose padding rows the full step also holds.
  ///
  /// # Errors
  ///
  /// As [`batch_of`](Self::batch_of), and [`FeedError::Batch`](crate::feed::FeedError::Batch) for more units than
  /// `rows`.
  pub fn batch_padded(&mut self, units: &[u32], rows: usize) -> Result<(DeviceBatch, Arc<StepPlan>), TrainError> {
    let plan = self.plan_padded(units, rows)?;
    let batch = self.upload_packed(&plan, false)?;

    Ok((batch, Arc::new(plan)))
  }

  /// The plan of a one-off batch of `units`, laid out as [`batch_of`](Self::batch_of) lays it out, with nothing packed
  /// or uploaded: for a caller that lays the readings out itself.
  ///
  /// # Errors
  ///
  /// [`GuardError::Role`](crate::guard::GuardError::Role) for a unit that is not a training or validation unit.
  pub(crate) fn plan_of(&mut self, units: &[u32]) -> Result<Arc<StepPlan>, TrainError> {
    Ok(Arc::new(self.plan_padded(units, units.len())?))
  }

  /// The device batch of `plan`, a step this feed planned, packed and uploaded on the calling thread as the worker
  /// would have made it: its samples, and its dropout masks when they are drawn on the host.
  ///
  /// # Errors
  ///
  /// The errors of packing and uploading.
  pub(crate) fn packed(&mut self, plan: &StepPlan) -> Result<DeviceBatch, TrainError> {
    self.upload_packed(plan, true)
  }

  /// The `GradCache` chunks of `plan`, a step this feed only planned, packed and uploaded here a chunk of `chunk`
  /// readings at a time, each at the step's update: what the worker makes when the feed cuts steps itself.
  ///
  /// # Errors
  ///
  /// As [`batch_padded`](Self::batch_padded).
  pub(crate) fn chunks_of(&mut self, plan: &StepPlan, chunk: usize) -> Result<Vec<DeviceBatch>, TrainError> {
    let mut chunks = Vec::new();

    // A short batch's padding rows come last; a chunk holds its real readings and is padded to its size.
    for units in plan.units.chunks(chunk.max(1)) {
      let real = real_units(units);
      let (mut batch, spent) = self.batch_padded(&units[..real], units.len())?;
      batch.update = plan.update;
      self.recycle(spent);
      chunks.push(batch);
    }

    Ok(chunks)
  }

  /// The plan of `units` padded to `rows`, in a spare plan's buffers when one is kept.
  ///
  /// # Errors
  ///
  /// As [`plan_of`](Self::plan_of), and [`FeedError::Batch`](crate::feed::FeedError::Batch) for more units than
  /// `rows`.
  fn plan_padded(&mut self, units: &[u32], rows: usize) -> Result<StepPlan, TrainError> {
    let mut plan = self.spare.take().unwrap_or_default();
    let (_, scratch) = &mut self.eval;

    self
      .pool
      .install(|| feed_side(|| self.planner.plan((0, 0, 0), units, rows, &mut plan, scratch)))?;

    Ok(plan)
  }

  /// `plan` packed (streamed tiles only), its side table written and uploaded once, and its batch made from them, all
  /// on the calling thread; with `masks`, its dropout masks are drawn on the host when the feed draws them there,
  /// else the device draws or skips them.
  ///
  /// # Errors
  ///
  /// The errors of packing and uploading.
  fn upload_packed(&mut self, plan: &StepPlan, masks: bool) -> Result<DeviceBatch, TrainError> {
    let (step, _) = &mut self.eval;
    let stream = self.arena.is_none();
    let drawn = masks && self.host_masks;

    self.pool.install(|| {
      feed_side(|| -> Result<(), TrainError> {
        if stream {
          step.pack(self.source.frame(), plan, &self.cancel)?;
        }

        if masks {
          step.masks(self.sites.as_ref(), plan, self.seed);
        }

        step.side.clear();
        step.side.batch(plan);

        Ok(())
      })
    })?;

    self.upload_eval(plan, drawn)
  }

  /// The side table and samples of `plan`, already packed into the one-off slot, uploaded on the calling thread as
  /// one batch; with `drawn`, the dropout masks drawn on the host go with it, else the device draws or skips them.
  ///
  /// # Errors
  ///
  /// The errors of uploading.
  ///
  /// # Panics
  ///
  /// In debug builds, off the feed's step thread.
  ///
  /// # Examples
  ///
  /// [`batch_of`](Self::batch_of) reaches it for every one-off batch; the test
  /// `a_resident_batch_packed_ahead_is_uploaded_on_the_step_thread` in `feed::tests::thread` takes a batch packed
  /// ahead through it.
  pub(super) fn upload_eval(&mut self, plan: &StepPlan, drawn: bool) -> Result<DeviceBatch, TrainError> {
    self.owner.check("Feed::upload_eval");

    let (step, _) = &mut self.eval;
    let device = self.compute.device().clone();
    let mut side = step
      .side
      .upload(&device)
      .ok_or_else(|| FeedError::Batch("a batch wrote no side table".to_owned()))?;
    self.uploads.side += 1;

    let HostStep { tiles, masks, .. } = step;
    let samples = match self.arena.as_deref() {
      Some(arena) => Samples::Resident(arena),
      None => Samples::Stream(tiles),
    };
    let channels = self.source.frame().channels().len();

    assemble(
      plan,
      samples,
      drawn.then_some(masks),
      &mut side,
      (self.seed, channels),
      &self.compute,
      &mut self.uploads,
    )
  }
}
