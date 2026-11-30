//! The feed's worker thread: the [`Job`] it runs, the [`Message`]s it sends the device thread, and the [`Hold`] it
//! waits on.

use std::sync::mpsc::{Receiver, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};

use rayon::ThreadPool;
use the_store::Cancel;

use super::host::HostStep;
use super::masks::MaskSites;
use super::plan::{PlanScratch, Planner, StepPlan};
use super::side::real_units;
use super::thread::feed_side;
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

/// A hold the worker waits on between two steps, so a caller that needs every core (an evaluation) has them.
///
/// A hold is a child of the feed's `stop`: lifting it fires it, and so does a stop, so the worker sleeps until one
/// of the two and never wakes to look.
#[derive(Debug)]
pub(super) struct Hold {
  /// Fires when the feed is dropped.
  stop: Cancel,
  /// The hold in force, if any: a child of `stop`, fired when lifted.
  held: Mutex<Option<Cancel>>,
}

impl Hold {
  /// No hold, under the feed's `stop`.
  pub(super) fn new(stop: Cancel) -> Self {
    Self {
      stop,
      held: Mutex::new(None),
    }
  }

  /// Waits while a hold is set and `stop` has not fired; a hold set again while the worker woke is waited on too.
  pub(super) fn wait(&self) {
    loop {
      let current = self.held.lock().unwrap_or_else(PoisonError::into_inner).clone();

      match current {
        Some(hold) if !self.stop.is_cancelled() && !hold.is_cancelled() => hold.wait(),
        _ => return,
      }
    }
  }

  /// Sets the hold (`true`) or lifts it, waking the worker at once (`false`).
  pub(super) fn set(&self, on: bool) {
    let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);

    if on {
      if held.as_ref().is_none_or(Cancel::is_cancelled) {
        *held = Some(self.stop.child());
      }
    } else if let Some(hold) = held.take() {
      hold.cancel();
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
  /// Whether the step's batch (or its chunks) is made at all: false when the feed only plans.
  pub(super) batches: bool,
  /// Readings per `GradCache` chunk; 0 makes the step's batch whole.
  pub(super) chunk: usize,
  /// Whether the step's loss masks are built here.
  pub(super) step_masks: bool,
  /// The windowed model's window, when a feed that only plans lays each step's fixed windows out here.
  pub(super) window: Option<usize>,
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
        self.hold.wait();

        let Ok(mut slot) = free.recv() else {
          return;
        };
        // A plan given back, or a new one while none is.
        let mut plan = Box::new(plans.try_recv().unwrap_or_default());

        self.sampler.batch(epoch, index, &mut units);

        let built = self.pool.install(|| {
          feed_side(|| -> Result<(), TrainError> {
            let at = (epoch, index, update);

            self.planner.plan(at, &units, rows, &mut plan, &mut scratch)?;
            self.build(&mut slot, &plan, at, &mut scratch)
          })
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

  /// Fills `slot` for `plan`, the step at `at`: its loss masks' tables, then its batch (packed, its dropout masks
  /// drawn, its tables written) or each of its `GradCache` chunks (planned at the step's position, packed, its tables
  /// written); for a feed that only plans, the windowed model's fixed windows when it lays them out.
  ///
  /// # Errors
  ///
  /// The errors of the loss masks, of planning a chunk, of packing and of the windowed layout.
  fn build(
    &self,
    slot: &mut HostStep,
    plan: &StepPlan,
    at: (u64, u64, u64),
    scratch: &mut PlanScratch,
  ) -> Result<(), TrainError> {
    slot.side.clear();
    slot.loss = None;
    slot.used = 0;

    if self.step_masks {
      slot.loss = Some(slot.side.masks(plan, self.sampler.batch_size() as usize)?);
    }

    if !self.batches {
      // The windowed model reads no tile: its fixed windows are the step's only samples.
      if let Some(window) = self.window {
        let planner = &self.planner;

        slot
          .windowed
          .lay_out(&planner.frame, &planner.class_of, plan, window, &planner.ladder)?;
      }

      return Ok(());
    }

    if self.chunk == 0 {
      if self.stream {
        slot.pack(&self.planner.frame, plan, &self.cancel)?;
      }

      slot.masks(self.sites.as_ref(), plan, self.seed);
      slot.side.batch(plan);

      return Ok(());
    }

    // A short batch's padding rows come last; a chunk holds its real readings and is padded to its size.
    for (index, units) in plan.units.chunks(self.chunk).enumerate() {
      let real = real_units(units);
      let chunk = slot.chunk(index);

      self
        .planner
        .plan(at, &units[..real], units.len(), &mut chunk.plan, scratch)?;

      if self.stream {
        slot.pack_chunk(index, &self.planner.frame, &self.cancel)?;
      }

      let HostStep { chunks, side, .. } = &mut *slot;
      side.batch(&chunks[index].plan);
      slot.used = index + 1;
    }

    Ok(())
  }
}
