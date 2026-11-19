//! A picked run, trained: the bill check, the lifecycle with the worker's tier, owner and claim, its outcome counted,
//! the claim given back and the device's allocator cleaned up.

use the_runs::claims::Claimer;

use super::{Pick, Worker};
use crate::contrastive::run_planned;
use crate::error::TrainError;
use crate::lifecycle::Outcome;
use crate::matrix::inputs::{Checked, check};
use crate::plan::PlannedRun;

impl<'w> Worker<'w> {
  /// Checks a picked run's inputs and trains it, then gives its claim back, and cleans the device's allocator up when
  /// no other slot is training.
  ///
  /// # Errors
  ///
  /// What ends the whole walk: inputs on neither side, inputs that are not the plan's exact ones, a run key this
  /// machine computes otherwise.
  pub(super) fn train(&self, pick: Pick<'w>) -> Result<(), TrainError> {
    let Pick { run, claimer } = pick;
    let trained = self.attempt(run, claimer);

    if let Some(claimer) = claimer
      && let Err(error) = claimer.release()
    {
      tracing::warn!(run = %run.name, %error, "the claim could not be given back; it lapses by itself");
    }

    self.idle();

    trained
  }

  /// One run: the bill check, then the lifecycle, its outcome counted.
  ///
  /// # Errors
  ///
  /// As [`Worker::train`].
  fn attempt(&self, run: &'w PlannedRun, claimer: Option<Claimer<'w>>) -> Result<(), TrainError> {
    let inputs = match check(
      &self.reading,
      run,
      || self.view(&run.spec.tasks),
      self.provider,
      self.cancel,
    ) {
      Ok(Checked::Ready(inputs)) => inputs,
      Ok(Checked::Refused(why)) => {
        tracing::warn!(run = %run.name, %why, "run refused");
        self.shared().outcome.refused.push((run.key, why));

        return Ok(());
      }
      Err(error) if error.is_cancelled() => {
        self.stopped(run);

        return Ok(());
      }
      Err(error) => return Err(error),
    };

    let owner = self.options.owner.as_str();
    let remote = self.options.remote;
    let reading = &self.reading;
    let configure = self.steering.configure;

    let outcome = run_planned(
      reading,
      &inputs,
      self.compute,
      &self.options.exec,
      self.cancel,
      &self.arenas,
      |life| {
        let mut life = life;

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
      Ok(Outcome::Finished(done)) => {
        tracing::info!(run = %run.name, "run finished");

        if self.options.evaluate {
          self.evaluated(&done);
        }

        // Before the claim is given back: a record left off the tier would have every other machine train it again.
        if remote {
          self.pushed(run);
        }

        self.shared().outcome.finished.push(run.key);
      }
      Ok(Outcome::Hit(done)) => {
        if self.options.evaluate {
          self.evaluated(&done);
        }

        self.shared().outcome.hits.push(run.key);
      }
      Ok(Outcome::Busy(holder)) => {
        tracing::info!(run = %run.name, pid = ?holder.pid, "run held by another process here");
        self.shared().outcome.skipped_busy.push(run.key);
      }
      Ok(Outcome::Superseded(why)) => {
        tracing::info!(run = %run.name, ?why, "run superseded: another worker got there first; moving on");
        self.shared().outcome.superseded.push(run.key);
      }
      Ok(Outcome::Stopped { .. }) => self.stopped(run),
      Err(error) if error.is_cancelled() => self.stopped(run),
      Err(error) => {
        tracing::warn!(run = %run.name, %error, "run failed; this worker does not start it again");
        self.shared().outcome.failed.push((run.key, error.to_string()));
      }
    }

    Ok(())
  }

  /// Ends the walk at `run`, which a stop interrupted.
  fn stopped(&self, run: &PlannedRun) {
    let mut shared = self.shared();

    shared.ended = true;
    shared.outcome.stopped.get_or_insert(run.key);
  }
}
