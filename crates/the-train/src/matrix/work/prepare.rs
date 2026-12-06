//! The next run prepared one ahead, with one slot: while run k trains, a thread of its own checks the run the walk
//! gives next against its bill, fetches its recordings from the tier, and loads its scorer. Nothing is claimed ahead,
//! and nothing touches the device. At the next pick the prepared run is used as a check made then would be; any
//! other pick drops it.

use std::thread::{Scope, ScopedJoinHandle};

use the_store::Cancel;

use super::{SlotState, Worker};
use crate::contrastive::{ContrastiveFit, Scorer, fold_readings};
use crate::error::TrainError;
use crate::matrix::inputs::{Checked, check};

/// A run checked and loaded ahead of its pick.
pub(super) struct Prepared {
  /// What its check found, as a check at pick time would.
  pub(super) checked: Result<Checked, TrainError>,
  /// Its scorer, when the check found its inputs ready.
  pub(super) scorer: Option<Result<Scorer, TrainError>>,
}

/// A run being prepared on its own thread.
pub(super) struct Ahead<'s> {
  /// The run's index in the plan.
  index: usize,
  /// Stops the preparation when its run is not the one picked.
  cancel: Cancel,
  /// The thread, answering with the prepared run.
  thread: ScopedJoinHandle<'s, Prepared>,
}

impl<'s> Ahead<'s> {
  /// The run at `index` prepared by `worker` on a thread `the-prepare` in `scope`; `None`, logged, when the thread
  /// cannot start.
  pub(super) fn start(worker: &'s Worker<'_>, index: usize, scope: &'s Scope<'s, '_>) -> Option<Self> {
    let cancel = worker.cancel.child();
    let leg = cancel.clone();
    let started = std::thread::Builder::new()
      .name("the-prepare".to_owned())
      .spawn_scoped(scope, move || worker.prepared(index, &leg));

    match started {
      Ok(thread) => Some(Self { index, cancel, thread }),
      Err(error) => {
        tracing::warn!(
          error = %the_store::WithCauses(&error),
          "the next run could not be prepared ahead; it is checked at its pick"
        );
        None
      }
    }
  }

  /// The index of the run being prepared.
  pub(super) const fn index(&self) -> usize {
    self.index
  }

  /// Stops the preparation, waits for its thread and drops what it made.
  pub(super) fn drop_unused(self) {
    self.cancel.cancel();

    if self.thread.join().is_err() {
      tracing::warn!(index = self.index, "the thread preparing the next run panicked");
    }

    tracing::debug!(
      index = self.index,
      "the run prepared ahead was not the one picked; dropped"
    );
  }
}

impl Worker<'_> {
  /// Starts preparing the run the walk gives next, while the slot trains the one it just picked: with one slot, the
  /// prepare overlap on, off a rayon worker, and nothing prepared already.
  pub(super) fn prepare_next<'s>(&'s self, slot: &mut SlotState<'s, '_>, scope: &'s Scope<'s, '_>) {
    if self.running() != 1
      || !self.steering.overlap.prepare
      || slot.ahead.is_some()
      || rayon::current_thread_index().is_some()
    {
      return;
    }

    let Some(index) = self.shared().walk.peek() else {
      return;
    };

    slot.ahead = Ahead::start(self, index, scope);
  }

  /// The check of the run at `index`, with its scorer loaded and its program built for a pick that takes it: made
  /// before its turn when it is the one made ready or prepared, and now otherwise.
  pub(super) fn checked(
    &self,
    index: usize,
    slot: &mut SlotState<'_, '_>,
  ) -> (Result<Checked, TrainError>, Option<Scorer>, Option<ContrastiveFit>) {
    if let Some(ready) = slot.ready.take()
      && ready.index == index
    {
      return (ready.checked, ready.scorer, ready.program);
    }

    if let Some(ahead) = slot.ahead.take() {
      if ahead.index == index {
        if let Ok(prepared) = ahead.thread.join() {
          return (prepared.checked, prepared.scorer.and_then(Result::ok), None);
        }

        tracing::warn!(index, "the thread preparing this run panicked; it is checked now");
      } else {
        ahead.drop_unused();
      }
    }

    let run = &self.plan.runs[index];

    (
      check(
        &self.reading,
        run,
        || self.view(&run.spec.tasks),
        self.provider,
        self.cancel,
      ),
      None,
      None,
    )
  }

  /// The leg run ahead for the run at `index`: its recordings fetched, its check, its readings and its scorer. It
  /// makes store artifacts and no device call.
  pub(super) fn prepared(&self, index: usize, cancel: &Cancel) -> Prepared {
    let run = &self.plan.runs[index];

    // Fetched first, so the check's builds and the run read local recordings; a view that does not open is the
    // check's to report, in its place.
    if let Ok(view) = self.view(&run.spec.tasks)
      && let Err(error) = view.prefetch(cancel)
    {
      tracing::debug!(run = %run.name, %error, "the next run's recordings were not fetched ahead");
    }

    let checked = check(&self.reading, run, || self.view(&run.spec.tasks), self.provider, cancel);
    let scorer = match &checked {
      Ok(Checked::Ready(inputs)) => Some(
        fold_readings(
          &self.reading,
          &inputs.view,
          &inputs.frame,
          &inputs.spec.recipe,
          None,
          cancel,
        )
        .and_then(|stored| Scorer::load(&self.reading, inputs, stored, cancel)),
      ),
      _ => None,
    };

    Prepared { checked, scorer }
  }
}
