//! A picked run, trained on its slot: the bill check (prepared ahead when it can be), the lifecycle with the worker's
//! tier, owner and claim, the held-out embedding, then the device given up and the rest handed to the tail.

use std::thread::Scope;

use the_runs::claims::Claimer;

use super::tail::{Ended, Entry, TailJob, Trained};
use super::{Pick, SlotParts, SlotState, Worker};
use crate::contrastive::Inputs;
use crate::contrastive::run_planned;
use crate::error::TrainError;
use crate::evaluate::{HeldOutLeg, embed_leg_on};
use crate::lifecycle::{FinishedRun, OpenUploads, Outcome};
use crate::matrix::inputs::Checked;
use crate::plan::PlannedRun;

// Cleaning the allocator costs the next run its warm pages: between two seeds of one fold the pool is kept, unless it
// holds too much of the device.
/// Reserved device memory above this share of the device's total cleans the allocator without a fold change.
const CLEAN_ABOVE_PERCENT: u64 = 50;

#[cfg(all(test, feature = "testing"))]
thread_local! {
  /// The allocator cleanups [`Worker::idle`] made on this thread.
  pub(super) static CLEANUPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl<'w> Worker<'w> {
  /// Checks a picked run's inputs and trains it, embeds its held-out readings when the options ask, gives the device
  /// up, hands the rest to the slot's tail, and starts the slots `auto` adds once the run's peak is known.
  ///
  /// # Errors
  ///
  /// What ends the whole walk: inputs on neither side, inputs that are not the plan's exact ones, a run key this
  /// machine computes otherwise. The run's claim is given back first.
  pub(super) fn train<'s>(
    &'s self,
    pick: Pick<'w>,
    slot: &mut SlotState<'s, 'w>,
    scope: &'s Scope<'s, '_>,
  ) -> Result<(), TrainError> {
    let Pick { index, run, claimer } = pick;
    let (ended, uploads, error) = self.attempt(index, run, claimer, slot, scope);
    // Measured before `idle` may clean the allocator up: what it reserves then is the run's peak.
    let added = self.measured(&ended);

    self.idle(run);

    slot.tail.hand(TailJob {
      run,
      claimer,
      before: std::mem::take(&mut slot.pending),
      ended,
      uploads,
    });

    for index in added {
      scope.spawn(move || self.slot(scope, index));
    }

    error.map_or(Ok(()), Err)
  }

  /// One run on its slot: the bill check, then the lifecycle, then its held-out embedding; how it ended, its
  /// uploader still open, and the error that ends the walk.
  fn attempt<'s>(
    &'s self,
    index: usize,
    run: &'w PlannedRun,
    claimer: Option<Claimer<'w>>,
    slot: &mut SlotState<'s, 'w>,
    scope: &'s Scope<'s, '_>,
  ) -> (Ended, Option<OpenUploads>, Option<TrainError>) {
    let (checked, scorer, program) = self.checked(index, slot);
    let inputs = match checked {
      Ok(Checked::Ready(inputs)) => inputs,
      Ok(Checked::Refused(why)) => {
        tracing::warn!(run = %run.name, %why, "run refused");

        return (Ended::Entry(Entry::Refused(run.key, why)), None, None);
      }
      Err(error) if error.is_cancelled() => {
        self.stopped(run);

        return (Ended::Nothing, None, None);
      }
      Err(error) => return (Ended::Nothing, None, Some(error)),
    };

    // This run starts: the next one is prepared while it trains.
    self.prepare_next(slot, scope);

    let owner = self.options.owner.as_str();
    let remote = self.options.remote;
    let evaluate = self.options.evaluate;
    let reading = &self.reading;
    let configure = self.steering.configure;
    let parts = SlotParts {
      arenas: &self.arenas,
      pool: slot.pool.as_ref(),
      scorer,
      program,
    };

    let outcome = run_planned(
      reading,
      &inputs,
      self.compute,
      &self.options.exec,
      self.cancel,
      parts,
      |life| {
        // Every state records the worker's choice, so `the train resume` evaluates the run only when it would have.
        let mut life = life.with_evaluate(evaluate);

        if remote {
          life = life.with_remote(reading, owner);
        }

        if let Some(claimer) = claimer {
          life = life.with_claim(claimer);
        }

        match configure {
          Some(configure) => configure(life),
          None => life,
        }
      },
    );

    match outcome {
      Ok((Outcome::Finished(done), uploads)) => {
        tracing::info!(run = %run.name, "run finished");

        let held = self.held(&done, *inputs, slot);

        (
          Ended::Finished(Box::new(Trained {
            done,
            fresh: true,
            held,
          })),
          uploads,
          None,
        )
      }
      Ok((Outcome::Hit(done), uploads)) => {
        let held = self.held(&done, *inputs, slot);

        (
          Ended::Finished(Box::new(Trained {
            done,
            fresh: false,
            held,
          })),
          uploads,
          None,
        )
      }
      Ok((Outcome::Busy(holder), uploads)) => {
        tracing::info!(run = %run.name, pid = ?holder.pid, "run held by another process here");

        (Ended::Entry(Entry::Busy(run.key)), uploads, None)
      }
      Ok((Outcome::Superseded(why), uploads)) => {
        tracing::info!(run = %run.name, ?why, "run superseded: another worker got there first; moving on");

        (Ended::Entry(Entry::Superseded(run.key)), uploads, None)
      }
      Ok((Outcome::Stopped { .. }, uploads)) => {
        self.stopped(run);

        (Ended::Nothing, uploads, None)
      }
      Err(error) if error.is_cancelled() => {
        self.stopped(run);

        (Ended::Nothing, None, None)
      }
      Err(error) => {
        tracing::warn!(
          run = %run.name,
          error = %the_store::WithCauses(&error),
          "run failed; this worker does not start it again"
        );

        let reason = the_store::WithCauses(&error).to_string();

        (Ended::Entry(Entry::Failed(run.key, reason)), None, None)
      }
    }
  }

  /// The device leg of `done`'s held-out evaluation, when the options ask for one, on `inputs`, the fold's inputs the
  /// run trained on (rebuilt only when they do not make its key); the slot's next pick is taken, and its run built,
  /// while the embedding's last read is queued, when the slot builds ahead.
  fn held<'s>(
    &'s self,
    done: &FinishedRun,
    inputs: Inputs,
    slot: &mut SlotState<'s, 'w>,
  ) -> Option<Result<HeldOutLeg, TrainError>> {
    if !self.options.evaluate {
      return None;
    }

    let given = Some(inputs);

    if !self.builds_ahead(slot) {
      return Some(embed_leg_on(
        &self.reading,
        done,
        given,
        self.compute,
        self.cancel,
        None,
      ));
    }

    let mut step = || -> Result<(), TrainError> {
      self.pick_early(slot);

      Ok(())
    };

    Some(embed_leg_on(
      &self.reading,
      done,
      given,
      self.compute,
      self.cancel,
      Some(&mut step),
    ))
  }

  /// Ends the walk at `run`, which a stop interrupted.
  pub(super) fn stopped(&self, run: &PlannedRun) {
    let mut shared = self.shared();

    shared.ended = true;
    shared.outcome.stopped.get_or_insert(run.key);
  }

  /// Counts one slot as no longer busy with `run`. When no other slot is, the device's allocator is cleaned up if the
  /// walk's next run reads another fold (or there is none), or if the allocator holds more than
  /// [`CLEAN_ABOVE_PERCENT`] of the device. The cleanup runs under the lock, so no slot starts on the device while
  /// the pool is given back; a slot still working keeps its allocations warm.
  pub(super) fn idle(&self, run: &PlannedRun) {
    // The bound is a heuristic, so a reading taken just before the lock is as good as one under it, and no pick waits
    // behind the device's answer.
    let above_bound = self.above_bound();
    let mut shared = self.shared();
    shared.busy = shared.busy.saturating_sub(1);

    if shared.busy > 0 {
      return;
    }

    let fold = |run: &PlannedRun| (run.spec.tasks.clone(), run.spec.held_out.clone());
    let fold_ends = shared
      .walk
      .peek()
      .is_none_or(|next| fold(&self.plan.runs[next]) != fold(run));

    if fold_ends || above_bound {
      // The one device call made under the lock, on purpose: the lock is the barrier that keeps every other slot from
      // picking a run and starting on the device until the allocator's pool is given back.
      the_compute::measure::cleanup(self.compute);

      #[cfg(all(test, feature = "testing"))]
      CLEANUPS.with(|count| count.set(count.get() + 1));
    }
  }

  /// Whether the allocator reserves more than [`CLEAN_ABOVE_PERCENT`] of the device's memory; `false` when either is
  /// not reported.
  fn above_bound(&self) -> bool {
    let total = self.compute.identity().memory_bytes;
    let reserved = the_compute::measure::memory(self.compute).map(|memory| memory.reserved);

    above(reserved, total)
  }
}

/// Whether `reserved` bytes are more than [`CLEAN_ABOVE_PERCENT`] of `total`; `false` when either is unknown.
pub(super) fn above(reserved: Option<u64>, total: Option<u64>) -> bool {
  match (reserved, total) {
    (Some(reserved), Some(total)) => u128::from(reserved) * 100 > u128::from(total) * u128::from(CLEAN_ABOVE_PERCENT),
    _ => false,
  }
}
