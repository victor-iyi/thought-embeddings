//! A [`Feed`] that only plans: its plans handed out, the windowed model's steps its worker laid out ahead handed to
//! the step thread and uploaded there, and its plans given back.

use std::sync::Arc;

use the_nn::windowed::WindowedBatch;

use super::Feed;
use crate::error::TrainError;
use crate::feed::FeedError;
use crate::feed::job::Message;
use crate::feed::ladder::Ladder;
use crate::feed::plan::StepPlan;

impl Feed {
  /// The next step's plan alone, or `None` at the end of the epoch, from a feed started with
  /// [`FeedOptions::plan_only`](crate::feed::FeedOptions::plan_only): the caller packs the step itself (as
  /// [`batch_padded`](Self::batch_padded) does, a piece at a time). Called on the device thread.
  ///
  /// # Errors
  ///
  /// [`FeedError::Batch`] for a feed that packs its steps; as [`next`](Self::next) otherwise.
  pub fn next_plan(&mut self) -> Result<Option<Arc<StepPlan>>, TrainError> {
    if !self.plan_only {
      return Err(FeedError::Batch("a feed that packs its steps hands them out with `next`".to_owned()).into());
    }

    let channels = self.channels.as_ref().ok_or(FeedError::Stopped)?;
    let message = channels.ready.recv().map_err(|_| FeedError::Stopped)?;

    match message {
      Message::Step(slot, plan, scratch_bytes) => {
        self.refused += u64::from(plan.refused);
        self.scratch_bytes = scratch_bytes;

        if let Some(bytes) = self.slots.get_mut(slot.id) {
          *bytes = slot.capacity();
        }

        // A slot whose windows were laid out waits for the step thread to take them; the one before it, never
        // taken, goes back to the ring.
        let back = if slot.windowed.is_built() {
          self.laid.get_mut().replace(slot)
        } else {
          Some(slot)
        };

        if let Some(back) = back {
          let _ = channels.free.try_send(back);
        }

        Ok(Some(Arc::new(*plan)))
      }
      Message::End => Ok(None),
      Message::Failed(error) => Err(error),
    }
  }

  /// The windowed model's batch of `plan`, the last plan [`next_plan`](Self::next_plan) handed out, as the feed's
  /// worker laid it out with `window` samples a window, uploaded here on the step thread; `None` when the worker laid
  /// out no such layout (a feed without [`FeedOptions::windowed`](crate::feed::FeedOptions::windowed), one that
  /// builds nothing ahead, another plan, window or ladder), and the caller lays the step out itself. A layout is
  /// handed out once.
  ///
  /// The bytes are those [`WindowedHost::build`](crate::feed::windowed::WindowedHost::build) makes of `plan` with
  /// `window` and `ladder` over this feed's source.
  ///
  /// # Panics
  ///
  /// In debug builds, off the feed's step thread.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use std::sync::Arc;
  ///
  /// use the_train::feed::{Feed, FeedMode, FeedOptions, FeedSource};
  /// use the_train::guard::TrainFrame;
  /// use the_train::sampler::sampler;
  /// use the_train::testing::{WINDOWED_WINDOW, test_compute, windowed_recipe};
  /// use the_view::{Protocol, Split, View, testing};
  ///
  /// let root = testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::cap_reading_cohort(&store, "reading", 1)?;
  ///
  /// let recipe = windowed_recipe(&store, "reading")?;
  /// let view = View::open(&store, "reading")?;
  /// let epochs = view.epochs(&recipe.epoch("eeg")?)?;
  /// let masks = view.masks(&epochs, recipe.unit_kind())?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, recipe.unit_kind()))?;
  /// let frame = Arc::new(TrainFrame::new(view.frame(&epochs, &recipe.signal())?.fold(&masks, &splits, 0)?, &splits)?);
  /// let plans = sampler(&frame, &recipe.sampler, 1)?;
  /// let options = FeedOptions { plan_only: true, mode: FeedMode::Stream, ..FeedOptions::from_recipe(&recipe, 1) };
  ///
  /// let mut feed = Feed::start(FeedSource::new(frame, None)?, plans, (0, 0), &options, &test_compute()?)?;
  /// let plan = feed.next_plan()?.ok_or("the first epoch has a step")?;
  /// let window = WINDOWED_WINDOW as usize;
  ///
  /// // The worker laid the step's windows out; this thread uploads them, once.
  /// let fixed = feed.laid_out(&plan, window, &options.ladder, 1).ok_or("laid out on the worker")?;
  ///
  /// assert_eq!(fixed.rows, plan.rows());
  /// assert!(feed.laid_out(&plan, window, &options.ladder, 1).is_none(), "handed out once");
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn laid_out(&self, plan: &StepPlan, window: usize, ladder: &Ladder, seed: u64) -> Option<WindowedBatch> {
    let mut slot = {
      let mut laid = self.laid.borrow_mut();

      if !laid
        .as_ref()
        .is_some_and(|slot| slot.windowed.holds(plan, window, ladder))
      {
        return None;
      }

      laid.take()?
    };

    self.owner.check("Feed::laid_out");

    let fixed = slot.windowed.upload(plan, seed, &self.compute);

    if let Some(channels) = self.channels.as_ref() {
      let _ = channels.free.try_send(slot);
    }

    Some(fixed)
  }

  /// Gives a plan back once its step is done, so its buffers are reused: by the next one-off batch while none is
  /// kept for it, else by the worker.
  pub fn recycle(&mut self, plan: Arc<StepPlan>) {
    // The step is done: windows laid out for it and never taken go back to the worker.
    if self
      .laid
      .get_mut()
      .as_ref()
      .is_some_and(|slot| slot.windowed.is_of(&plan))
      && let (Some(slot), Some(channels)) = (self.laid.get_mut().take(), self.channels.as_ref())
    {
      let _ = channels.free.try_send(slot);
    }

    let Ok(plan) = Arc::try_unwrap(plan) else {
      return;
    };

    if self.spare.is_none() {
      self.spare = Some(plan);
    } else if let Some(channels) = self.channels.as_ref() {
      let _ = channels.plans.try_send(plan);
    }
  }
}
