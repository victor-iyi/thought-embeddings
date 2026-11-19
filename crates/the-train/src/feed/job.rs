//! The feed's worker thread: the [`Job`] it runs, the [`Message`]s it sends the device thread, and the [`Hold`] it
//! waits on.

use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use rayon::ThreadPool;
use the_store::Cancel;

use super::host::HostStep;
use super::masks::MaskSites;
use super::plan::{PlanScratch, Planner, StepPlan};
use crate::error::TrainError;
use crate::sampler::Sampler;

/// What the worker sends the device thread.
pub(super) enum Message {
  /// A planned step, its ring slot, and the bytes the worker's plan scratch holds after planning it.
  Step(Box<HostStep>, Box<StepPlan>, usize),
  /// The epoch ended.
  End,
  /// The worker failed and stopped.
  Failed(TrainError),
}

/// A flag the worker waits on between two steps, so a caller that needs every core (an evaluation) has them.
#[derive(Debug, Default)]
pub(super) struct Hold {
  /// Whether the worker holds.
  held: Mutex<bool>,
  /// Wakes the worker when the hold is lifted.
  lifted: Condvar,
}

impl Hold {
  /// Waits while the hold is set, waking at least every 50 ms to see whether `stop` fired.
  pub(super) fn wait(&self, stop: &Cancel) {
    let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);

    while *held && !stop.is_cancelled() {
      held = self
        .lifted
        .wait_timeout(held, Duration::from_millis(50))
        .unwrap_or_else(PoisonError::into_inner)
        .0;
    }
  }

  /// Sets or lifts the hold.
  pub(super) fn set(&self, on: bool) {
    *self.held.lock().unwrap_or_else(PoisonError::into_inner) = on;

    if !on {
      self.lifted.notify_all();
    }
  }
}

/// What the worker thread runs with.
pub(super) struct Job {
  /// The plan builder.
  pub(super) planner: Planner,
  /// The sampler.
  pub(super) sampler: Arc<dyn Sampler>,
  /// The first step.
  pub(super) from: (u64, u64),
  /// The worker's own pool.
  pub(super) pool: Arc<ThreadPool>,
  /// The dropout sites to build host masks for; `None` builds none.
  pub(super) sites: Option<MaskSites>,
  /// Whether samples are packed on the host.
  pub(super) stream: bool,
  /// The run's seed.
  pub(super) seed: u64,
  /// The run's cancel token, polled between tiles.
  pub(super) cancel: Cancel,
  /// Set when the feed is dropped.
  pub(super) stop: Cancel,
  /// Set while the feed holds the worker.
  pub(super) hold: Arc<Hold>,
}

impl Job {
  /// Plans and packs steps from `from` on, epoch after epoch, until the feed is dropped or a step fails.
  pub(super) fn run(self, ready: &SyncSender<Message>, free: &Receiver<Box<HostStep>>, plans: &Receiver<StepPlan>) {
    let rows = self.sampler.batch_size() as usize;
    let (mut epoch, mut index) = self.from;
    let mut update = self.sampler.total(epoch) + index;
    let mut units = Vec::with_capacity(rows);
    let mut scratch = PlanScratch::default();

    while !self.stop.is_cancelled() {
      let len = self.sampler.epoch_len(epoch);

      while index < len {
        self.hold.wait(&self.stop);

        let Ok(mut slot) = free.recv() else {
          return;
        };
        // A plan given back, or a new one while none is.
        let mut plan = Box::new(plans.try_recv().unwrap_or_default());

        self.sampler.batch(epoch, index, &mut units);

        let built = self.pool.install(|| -> Result<(), TrainError> {
          self
            .planner
            .plan((epoch, index, update), &units, rows, &mut plan, &mut scratch)?;

          if self.stream {
            slot.pack(&self.planner.frame, &plan, &self.cancel)?;
          }

          slot.masks(self.sites.as_ref(), &plan, self.seed);

          Ok(())
        });

        let message = match built {
          Ok(()) => Message::Step(slot, plan, scratch.working_capacity()),
          Err(error) => {
            let _ = ready.send(Message::Failed(error));
            return;
          }
        };

        if ready.send(message).is_err() || self.stop.is_cancelled() {
          return;
        }

        index += 1;
        update += 1;
      }

      if ready.send(Message::End).is_err() {
        return;
      }

      epoch += 1;
      index = 0;
    }
  }
}
