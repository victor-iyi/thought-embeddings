//! What a worker's slots draw on besides the walk: the plan's dataset, opened once per task set, and each slot's
//! feed pool.

use std::sync::{Arc, PoisonError};

use rayon::{ThreadPool, ThreadPoolBuilder};
use the_view::View;

use super::{ViewCell, Worker};
use crate::contrastive::on_tasks;
use crate::error::TrainError;
use crate::feed::FeedOptions;

impl Worker<'_> {
  /// The plan's dataset on `tasks`, opened by its index key the first time a run reads those tasks.
  ///
  /// # Errors
  ///
  /// The view's errors: an index neither side holds or that does not read, a task the dataset does not have.
  pub(super) fn view(&self, tasks: &[String]) -> Result<Arc<View>, TrainError> {
    let mut wanted = tasks.to_vec();
    wanted.sort();
    wanted.dedup();

    // The list's lock is held only to find or add the task set's cell; the list is bounded by the plan's task sets.
    let cell = {
      let mut views = self.views.lock().unwrap_or_else(PoisonError::into_inner);

      if let Some((_, cell)) = views.iter().find(|(held, _)| *held == wanted) {
        Arc::clone(cell)
      } else {
        let cell = ViewCell::default();
        views.push((wanted.clone(), Arc::clone(&cell)));

        cell
      }
    };

    // Held while this task set's view opens; an open that failed leaves the cell empty, so the next run tries again.
    let mut slot = cell.lock().unwrap_or_else(PoisonError::into_inner);

    if let Some(view) = slot.as_ref() {
      return Ok(Arc::clone(view));
    }

    let view = Arc::new(on_tasks(
      View::of_index(&self.reading, self.plan.index)?,
      &wanted,
      self.cancel,
    )?);
    *slot = Some(Arc::clone(&view));

    Ok(view)
  }

  /// The feed pool of slot `index`, shared by every run it trains; `None` when it cannot be built (each feed then
  /// builds its own).
  pub(super) fn feed_pool(&self, index: usize) -> Option<Arc<ThreadPool>> {
    let threads = FeedOptions {
      threads: self.options.exec.feed_threads,
      ..FeedOptions::default()
    }
    .pool_threads();

    match ThreadPoolBuilder::new()
      .num_threads(threads)
      .thread_name(move |thread| format!("feed-{index}-{thread}"))
      .build()
    {
      Ok(pool) => Some(Arc::new(pool)),
      Err(error) => {
        tracing::warn!(
          error = %the_store::WithCauses(&error),
          "the slot's feed pool could not be built; each run's feed builds its own"
        );
        None
      }
    }
  }
}
