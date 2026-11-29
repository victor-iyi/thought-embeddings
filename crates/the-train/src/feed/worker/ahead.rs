//! The next one-off batch planned and packed on a [`Feed`]'s pool while the device thread runs the one before it.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, sync_channel};

use the_nn::batch::DeviceBatch;

use super::Feed;
use crate::error::TrainError;
use crate::feed::FeedError;
use crate::feed::host::HostStep;
use crate::feed::plan::{PlanScratch, StepPlan};
use crate::feed::thread::feed_side;

/// A batch packed ahead: the one-off buffers it was made in, its plan, and whether planning and packing succeeded.
pub(super) type Packed = Box<(HostStep, PlanScratch, StepPlan, Result<(), TrainError>)>;

/// The one batch packed ahead of the device thread: the pool job's answer, sent once.
pub(super) type Ahead = Receiver<Packed>;

impl Feed {
  /// Starts planning and packing the one-off batch of `units` on the feed's pool, in the one-off buffers, as
  /// [`batch_of`](Self::batch_of) would; [`take_ahead`](Self::take_ahead) uploads it. A batch still packed ahead is
  /// taken back first, unused.
  ///
  /// # Errors
  ///
  /// [`FeedError::Stopped`] when the pool cannot hand a batch packed before back.
  pub(crate) fn pack_ahead(&mut self, units: &[u32]) -> Result<(), TrainError> {
    self.forget_ahead()?;

    let (mut step, mut scratch) = std::mem::take(&mut self.eval);
    let mut plan = self.spare.take().unwrap_or_default();
    let planner = self.planner.clone();
    let frame = Arc::clone(&self.source.frame);
    let cancel = self.cancel.clone();
    let stream = self.arena.is_none();
    let units = units.to_vec();
    let (done, ahead) = sync_channel(1);

    // A pool job only plans and packs host bytes; the side table and the samples are uploaded by the caller.
    self.pool.spawn(move || {
      feed_side(move || {
        let packed = planner
          .plan((0, 0, 0), &units, units.len(), &mut plan, &mut scratch)
          .and_then(|()| {
            if stream {
              step.pack(&frame, &plan, &cancel)
            } else {
              Ok(())
            }
          })
          .map(|()| {
            step.side.clear();
            step.side.batch(&plan);
          });

        // The feed may have been dropped meanwhile: the buffers then go with the job.
        let _ = done.send(Box::new((step, scratch, plan, packed)));
      });
    });

    self.ahead = Some(ahead);

    Ok(())
  }

  /// The batch [`pack_ahead`](Self::pack_ahead) started, once packed, uploaded on the calling (device) thread: equal
  /// to [`batch_of`](Self::batch_of) of the same units.
  ///
  /// # Errors
  ///
  /// [`FeedError::Batch`] when no batch is packed ahead; the errors of planning, packing and uploading.
  pub(crate) fn take_ahead(&mut self) -> Result<(DeviceBatch, Arc<StepPlan>), TrainError> {
    let Some(plan) = self.receive_ahead()? else {
      return Err(FeedError::Batch("no batch was packed ahead".to_owned()).into());
    };
    // The masks are left to the device, as a one-off evaluation batch's are.
    let batch = self.upload_eval(&plan, false)?;

    Ok((batch, Arc::new(plan)))
  }

  /// Waits for a batch still packed ahead and takes its buffers back, unused: nothing of it stays on the pool.
  ///
  /// # Errors
  ///
  /// [`FeedError::Stopped`] when the pool dropped the job without an answer.
  pub(crate) fn forget_ahead(&mut self) -> Result<(), TrainError> {
    // A failed pack is dropped with its batch: only a batch that is taken reports its error.
    if let Some(plan) = self.receive_ahead().or_else(|error| match error {
      TrainError::Feed(FeedError::Stopped) => Err(error),
      _ => Ok(None),
    })? {
      self.spare = Some(plan);
    }

    Ok(())
  }

  /// The plan of the batch packed ahead, its buffers back in the one-off slot; `None` when none was started.
  ///
  /// # Errors
  ///
  /// [`FeedError::Stopped`] when the pool dropped the job without an answer; the job's own error.
  fn receive_ahead(&mut self) -> Result<Option<StepPlan>, TrainError> {
    let Some(ahead) = self.ahead.take() else {
      return Ok(None);
    };
    let packed = ahead.recv().map_err(|_| FeedError::Stopped)?;
    let (step, scratch, plan, result) = *packed;

    self.eval = (step, scratch);

    match result {
      Ok(()) => Ok(Some(plan)),
      Err(error) => {
        self.spare = Some(plan);

        Err(error)
      }
    }
  }
}
