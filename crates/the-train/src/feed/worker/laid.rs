//! The windowed model's steps a [`Feed`]'s worker laid out ahead, handed to the step thread and uploaded there.

use the_nn::windowed::WindowedBatch;

use super::Feed;
use crate::feed::ladder::Ladder;
use crate::feed::plan::StepPlan;

impl Feed {
  /// The windowed model's batch of `plan`, the last plan [`next_plan`](Self::next_plan) handed out, as the feed's
  /// worker laid it out with `window` samples a window, uploaded here on the step thread; `None` when the worker laid
  /// out no such layout (a feed without [`FeedOptions::windowed`](crate::feed::FeedOptions::windowed), one that builds nothing ahead, another plan,
  /// window or ladder), and the caller lays the step out itself. A layout is handed out once.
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
}
