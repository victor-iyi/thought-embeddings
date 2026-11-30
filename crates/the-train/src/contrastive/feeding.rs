//! How [`ContrastiveFit`] reads its feed: started at the cursor, on a resident arena leased from a worker's pool when
//! it has one, and stepped past the end of an epoch.

use std::sync::Arc;

use the_nn::batch::DeviceBatch;
use the_store::Cancel;

use super::{ContrastiveError, ContrastiveFit};
use crate::error::TrainError;
use crate::feed::{Feed, FeedMode, StepPlan, resolved_mode};
use crate::matrix::Arenas;

impl ContrastiveFit {
  /// The same program, its resident arena leased from `arenas` (a worker's pool) when its feed first starts.
  pub(crate) fn sharing(mut self, arenas: Option<Arc<Arenas>>) -> Self {
    self.arenas = arenas;

    self
  }

  /// The feed, started at the cursor's batch when it is not running: on the arena leased from the worker's pool in
  /// resident mode, leased once per run. `cancel` (the run's interrupt) stops the lease or the build of a resident
  /// arena over the whole fold; a batch the feed builds is never stopped half way.
  ///
  /// # Errors
  ///
  /// [`TrainError::Cancelled`] when `cancel` fires while the arena is built; the errors of [`Feed::start_with`] and of
  /// [`Arenas::lease`].
  pub(super) fn feed(&mut self, cancel: &Cancel) -> Result<&mut Feed, TrainError> {
    if self.feed.is_none() {
      self.lease(cancel)?;

      let from = self.schedule.position(self.step);
      let feed = Feed::start_cancellable(
        self.source.clone(),
        Arc::clone(&self.sampler),
        from,
        &self.options,
        &self.compute,
        self.arena.clone(),
        cancel,
      )?;

      self.feed = Some(feed);
    }

    self.feed.as_mut().ok_or_else(|| ContrastiveError::Taken.into())
  }
}

impl ContrastiveFit {
  /// Notes the host bytes the running feed keeps (its ring and its one-off buffers) with the worker's pool, so a
  /// worker sizing `slots = "auto"` on unified memory counts them; nothing outside a worker.
  ///
  /// # Examples
  ///
  /// The test `a_trained_runs_host_bytes_reach_the_workers_pool` in `matrix::work::tests` trains a run in a worker and
  /// reads what it noted.
  pub(super) fn note_host(&self) {
    if let (Some(arenas), Some(feed)) = (&self.arenas, &self.feed) {
      arenas.note_host(feed.ring_bytes() + feed.eval_bytes());
    }
  }
}

// A program ends by being dropped, whichever way its run ended: the last place its feed's buffers can be read.
impl Drop for ContrastiveFit {
  fn drop(&mut self) {
    self.note_host();
  }
}

impl ContrastiveFit {
  /// Leases the resident arena from the worker's pool, once per run, when the feed reads one and a pool is given.
  ///
  /// # Errors
  ///
  /// The errors of [`Arenas::lease`]; [`TrainError::Cancelled`] when `cancel` fires while the arena is built.
  fn lease(&mut self, cancel: &Cancel) -> Result<(), TrainError> {
    if self.arena.is_none()
      && let Some(arenas) = &self.arenas
      && resolved_mode(&self.source, &self.options, &self.compute) == FeedMode::Resident
    {
      self.arena = Some(arenas.lease(&self.source, &self.compute, cancel)?);
    }

    Ok(())
  }

  /// Gets the feed going before the first slice: the arena leased from the worker's pool, and the feed started at
  /// the cursor, so its worker fills the prefetch while the lifecycle writes its phase line. A feed that would build
  /// its own resident arena over the whole fold is left to the first slice, where the run's interrupt is answered
  /// between slices.
  ///
  /// # Errors
  ///
  /// As [`feed`](Self::feed).
  pub(super) fn start_early(&mut self, cancel: &Cancel) -> Result<(), TrainError> {
    self.lease(cancel)?;

    let builds_its_own =
      self.arena.is_none() && resolved_mode(&self.source, &self.options, &self.compute) == FeedMode::Resident;

    if !builds_its_own {
      self.feed(cancel)?;
    }

    Ok(())
  }
}

/// The next step's plan of a feed that only plans, past the end of an epoch.
///
/// # Errors
///
/// The feed's errors, and [`ContrastiveError::Empty`] when two epochs in a row hold no batch.
pub(super) fn next_plan(feed: &mut Feed) -> Result<Arc<StepPlan>, TrainError> {
  for _ in 0..2 {
    if let Some(plan) = feed.next_plan()? {
      return Ok(plan);
    }
  }

  Err(ContrastiveError::Empty("the feed ended two epochs in a row without a batch".to_owned()).into())
}

/// The next step of `feed`, past the end of an epoch.
///
/// # Errors
///
/// The feed's errors, and [`ContrastiveError::Empty`] when two epochs in a row hold no batch.
pub(super) fn next_step(feed: &mut Feed) -> Result<(DeviceBatch, Arc<StepPlan>), TrainError> {
  for _ in 0..2 {
    if let Some(step) = feed.next()? {
      return Ok(step);
    }
  }

  Err(ContrastiveError::Empty("the feed ended two epochs in a row without a batch".to_owned()).into())
}
