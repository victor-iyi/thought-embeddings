//! A slot's tail: what follows a trained run once the device is done with it. In order: the held-out scoring and the
//! report, the run's uploader drained, the record pushed to the tier, the store's uploads flushed, the claim given
//! back, then the run's entries in the outcome. A thread of its own per slot, one job deep, or the slot itself.

use std::sync::mpsc::{SendError, SyncSender, sync_channel};
use std::thread::{Scope, ScopedJoinHandle};

use the_runs::claims::Claimer;
use the_store::Key;

use super::{WorkOutcome, Worker};
use crate::error::TrainError;
use crate::evaluate::{HeldOutLeg, score_leg};
use crate::lifecycle::{FinishedRun, OpenUploads};
use crate::plan::PlannedRun;

/// One line of a worker's outcome, kept until the runs before it are recorded.
#[derive(Debug)]
pub(super) enum Entry {
  /// A run trained to its record.
  Finished(Key),
  /// A run whose record existed.
  Hit(Key),
  /// A run another process or worker held.
  Busy(Key),
  /// A run another worker got to first.
  Superseded(Key),
  /// A run that ended failed, with why.
  Failed(Key, String),
  /// A run refused before any work, with why.
  Refused(Key, String),
  /// A finished run whose record is not on the tier.
  Unpushed(Key),
}

impl Entry {
  /// The failed held-out evaluation of `done`, in the words the outcome has always used.
  pub(super) fn evaluation(done: &FinishedRun, error: &TrainError) -> Self {
    tracing::warn!(run = %done.key(), error = %the_store::WithCauses(error), "the held-out evaluation failed");

    Self::Failed(done.key(), format!("evaluation: {}", the_store::WithCauses(error)))
  }

  /// Adds the entry to `outcome`, after those already there.
  fn record(self, outcome: &mut WorkOutcome) {
    match self {
      Self::Finished(key) => outcome.finished.push(key),
      Self::Hit(key) => outcome.hits.push(key),
      Self::Busy(key) => outcome.skipped_busy.push(key),
      Self::Superseded(key) => outcome.superseded.push(key),
      Self::Failed(key, why) => outcome.failed.push((key, why)),
      Self::Refused(key, why) => outcome.refused.push((key, why)),
      Self::Unpushed(key) => outcome.unpushed.push(key),
    }
  }
}

/// A finished run as its slot leaves it: trained now (`fresh`) or found finished by its lifecycle, with its
/// held-out embedding when the options evaluate.
pub(super) struct Trained {
  /// The run's record.
  pub(super) done: FinishedRun,
  /// Whether this worker trained it to its record now.
  pub(super) fresh: bool,
  /// The device leg of its held-out evaluation, when the options ask for one.
  pub(super) held: Option<Result<HeldOutLeg, TrainError>>,
}

/// How the slot left a picked run.
pub(super) enum Ended {
  /// Finished.
  Finished(Box<Trained>),
  /// Not finished: the one entry it makes (busy, superseded, failed, refused).
  Entry(Entry),
  /// Nothing to record: a stop, or an error that ends the walk.
  Nothing,
}

/// A picked run, handed from its slot to the tail once the device is done with it.
pub(super) struct TailJob<'w> {
  /// The run.
  pub(super) run: &'w PlannedRun,
  /// Its claim, given back last.
  pub(super) claimer: Option<Claimer<'w>>,
  /// What the walk found before this run, recorded first.
  pub(super) before: Vec<Entry>,
  /// How the slot left it.
  pub(super) ended: Ended,
  /// Its uploader, still open, drained before anything goes to the tier and before the claim is given back.
  pub(super) uploads: Option<OpenUploads>,
}

// The job crosses from the slot to the tail thread.
const _: fn() = || {
  /// Holds only for a `Send` type.
  fn sendable<T: Send>() {}

  sendable::<TailJob<'static>>();
};

/// Where a slot's jobs are finished: its tail thread, or the slot itself.
pub(super) struct Tail<'s, 'w> {
  /// The worker.
  worker: &'s Worker<'w>,
  /// The tail thread's queue, one job deep; `None` finishes each job on the slot.
  jobs: Option<SyncSender<TailJob<'w>>>,
  /// The tail thread.
  thread: Option<ScopedJoinHandle<'s, ()>>,
}

impl<'s, 'w> Tail<'s, 'w> {
  /// Slot `slot`'s tail: a thread `the-tail-<slot>` in `scope` when the worker overlaps its tail, else the slot
  /// itself. A slot on a rayon worker finishes its jobs itself: a pool thread never waits for a thread of ours.
  pub(super) fn start(worker: &'s Worker<'w>, scope: &'s Scope<'s, '_>, slot: usize) -> Self {
    let inline = Self {
      worker,
      jobs: None,
      thread: None,
    };

    if !worker.steering.overlap.tail || rayon::current_thread_index().is_some() {
      return inline;
    }

    // A rendezvous: run k's job is handed over only once the tail has taken run k-1's, so one job waits at most.
    let (jobs, queue) = sync_channel::<TailJob<'w>>(0);
    let delay = worker.steering.overlap.tail_delay();
    let started = std::thread::Builder::new()
      .name(format!("the-tail-{slot}"))
      .spawn_scoped(scope, move || {
        for job in queue {
          if !delay.is_zero() {
            std::thread::sleep(delay);
          }

          worker.finish(job);
        }
      });

    match started {
      Ok(thread) => Self {
        worker,
        jobs: Some(jobs),
        thread: Some(thread),
      },
      Err(error) => {
        tracing::warn!(
          error = %the_store::WithCauses(&error),
          "the tail thread could not be started; the slot finishes its runs itself"
        );
        inline
      }
    }
  }

  /// Hands `job` over: waits until the tail took the job before it, or finishes `job` here.
  pub(super) fn hand(&self, job: TailJob<'w>) {
    let Some(jobs) = &self.jobs else {
      return self.worker.finish(job);
    };

    // A tail that is gone (it panicked) leaves the job to the slot.
    if let Err(SendError(job)) = jobs.send(job) {
      self.worker.finish(job);
    }
  }

  /// Waits for the tail to finish every job handed over, then records `left`, what the walk found after the last.
  pub(super) fn close(mut self, left: Vec<Entry>) {
    drop(self.jobs.take());

    if let Some(thread) = self.thread.take()
      && thread.join().is_err()
    {
      tracing::warn!("the tail thread panicked; the runs it held were not all finished");
    }

    self.worker.record(left);
  }
}

impl Worker<'_> {
  /// Finishes `job`: its scoring and report, its uploader drained, its record pushed, the store's uploads flushed and
  /// its claim given back, in that order on every path; then its entries.
  pub(super) fn finish(&self, job: TailJob<'_>) {
    let TailJob {
      run,
      claimer,
      before,
      ended,
      mut uploads,
    } = job;
    let mut entries = before;

    if let Ended::Finished(finished) = ended {
      let Trained { done, fresh, held } = *finished;

      if let Some(held) = held
        && let Err(error) = self.scored(&done, held)
      {
        entries.push(Entry::evaluation(&done, &error));
      }

      // The record's push follows the drain, so it never pushes a segment the uploader is still pushing.
      drain(uploads.take());

      // Before the claim is given back: a record left off the tier would have every other machine train it again.
      if fresh && self.options.remote {
        entries.extend(self.pushed(run));
      }

      entries.push(if fresh {
        Entry::Finished(run.key)
      } else {
        Entry::Hit(run.key)
      });
    } else if let Ended::Entry(entry) = ended {
      entries.push(entry);
    }

    drain(uploads);

    // `settle` already checked the record on the tier; a flush that fails holds nothing back.
    if let Err(error) = self.reading.flush_uploads(self.cancel) {
      tracing::warn!(
        run = %run.name,
        error = %the_store::WithCauses(&error),
        "the store's uploads were not all flushed before the claim's release"
      );
    }

    if let Some(claimer) = claimer
      && let Err(error) = claimer.release()
    {
      tracing::warn!(
        run = %run.name,
        error = %the_store::WithCauses(&error),
        "the claim could not be given back; it lapses by itself"
      );
    }

    self.record(entries);
  }

  /// The host leg of `done`'s held-out evaluation, on the device leg's result.
  ///
  /// # Errors
  ///
  /// The device leg's error, and those of scoring.
  fn scored(&self, done: &FinishedRun, held: Result<HeldOutLeg, TrainError>) -> Result<(), TrainError> {
    match held? {
      HeldOutLeg::Reported(_) => Ok(()),
      HeldOutLeg::Embedded(held) => score_leg(&self.reading, done, *held, self.cancel).map(drop),
    }
  }

  /// Adds `entries` to the outcome, in their order.
  pub(super) fn record(&self, entries: Vec<Entry>) {
    if entries.is_empty() {
      return;
    }

    let mut shared = self.shared();

    for entry in entries {
      entry.record(&mut shared.outcome);
    }
  }
}

/// Drains and closes a run's uploader, when there is one.
fn drain(uploads: Option<OpenUploads>) {
  if let Some(uploads) = uploads {
    let _counts = uploads.close();
  }
}
