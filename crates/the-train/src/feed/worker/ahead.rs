//! The next one-off batch planned and packed on a [`Feed`]'s pool while the device thread runs the one before it.

use std::sync::Arc;
use std::sync::mpsc::{Receiver, sync_channel};

use the_nn::batch::DeviceBatch;
use the_nn::windowed::WindowedBatch;

use super::Feed;
use crate::error::TrainError;
use crate::feed::FeedError;
use crate::feed::host::HostStep;
use crate::feed::ladder::Ladder;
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
    self.start_ahead(units, None)
  }

  /// [`pack_ahead`](Self::pack_ahead) for the windowed model: the batch of `units` planned on the feed's pool and
  /// laid out there in fixed windows of `window` samples, its word axis rounded by `ladder`, as
  /// [`WindowedHost::build`](crate::feed::windowed::WindowedHost::build) lays it out;
  /// [`take_windows_ahead`](Self::take_windows_ahead) uploads it.
  ///
  /// # Errors
  ///
  /// As [`pack_ahead`](Self::pack_ahead).
  ///
  /// # Examples
  ///
  /// The test `a_windowed_batch_packed_ahead_is_the_batch_laid_out_here` in `feed::tests::windowed` compares it,
  /// byte for byte, with the batch laid out on the step thread.
  pub(crate) fn pack_windows_ahead(&mut self, units: &[u32], window: usize, ladder: &Ladder) -> Result<(), TrainError> {
    self.start_ahead(units, Some((window, ladder.clone())))
  }

  /// Starts the pool job of [`pack_ahead`](Self::pack_ahead), or of [`pack_windows_ahead`](Self::pack_windows_ahead)
  /// with `windowed`'s window and ladder.
  ///
  /// # Errors
  ///
  /// As [`pack_ahead`](Self::pack_ahead).
  fn start_ahead(&mut self, units: &[u32], windowed: Option<(usize, Ladder)>) -> Result<(), TrainError> {
    self.forget_ahead()?;

    let (mut step, mut scratch) = std::mem::take(&mut self.eval);
    let mut plan = self.spare.take().unwrap_or_default();
    let planner = self.planner.clone();
    let frame = Arc::clone(&self.source.frame);
    let class_of = Arc::clone(&self.source.class_of);
    let cancel = self.cancel.clone();
    let stream = self.arena.is_none();
    let units = units.to_vec();
    let (done, ahead) = sync_channel(1);

    // A pool job only plans and packs host bytes; the side table and the samples are uploaded by the caller.
    self.pool.spawn(move || {
      feed_side(move || {
        step.side.clear();

        let packed = planner
          .plan((0, 0, 0), &units, units.len(), &mut plan, &mut scratch)
          .and_then(|()| match &windowed {
            Some((window, ladder)) => step.windowed.lay_out(&frame, &class_of, &plan, *window, ladder),
            None if stream => step.pack(&frame, &plan, &cancel),
            None => Ok(()),
          })
          .map(|()| {
            // The windowed model reads no tile, so its batch has no side table.
            if windowed.is_none() {
              step.side.batch(&plan);
            }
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

  /// The windowed batch [`pack_windows_ahead`](Self::pack_windows_ahead) started, once laid out, uploaded on the
  /// calling (step) thread under `seed`: equal to the layout of [`plan_of`](Self::plan_of) of the same units.
  ///
  /// # Errors
  ///
  /// [`FeedError::Batch`] when no windowed batch is packed ahead; the errors of planning and of the layout.
  ///
  /// # Panics
  ///
  /// In debug builds, off the feed's step thread.
  ///
  /// # Examples
  ///
  /// The test `a_windowed_batch_packed_ahead_is_the_batch_laid_out_here` in `feed::tests::windowed` takes batches
  /// of one, three and eight readings and compares them with the layout made on the step thread.
  pub(crate) fn take_windows_ahead(&mut self, seed: u64) -> Result<(WindowedBatch, Arc<StepPlan>), TrainError> {
    let Some(plan) = self.receive_ahead()? else {
      return Err(FeedError::Batch("no windowed batch was packed ahead".to_owned()).into());
    };

    self.owner.check("Feed::take_windows_ahead");

    let (step, _) = &mut self.eval;

    if !step.windowed.is_built() {
      self.spare = Some(plan);

      return Err(FeedError::Batch("the batch packed ahead was packed in tiles, not windows".to_owned()).into());
    }

    let fixed = step.windowed.upload(&plan, seed, &self.compute);

    Ok((fixed, Arc::new(plan)))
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
