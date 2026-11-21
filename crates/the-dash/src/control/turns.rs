//! The turns of control requests to a live trainer: this server's queue for each run, and the trainer's own turn kept
//! by a request until its answer is decided.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

use the_runs::control::{Held, Request};
use the_store::io::Lane;
use the_store::{Cancel, Key};
use tokio::sync::OwnedMutexGuard;

use super::not_acknowledged;
use crate::http::Shared;
use crate::http::response::Response;

// The trainer's own turn file already keeps any two clients apart. This queue is kept beside it so that this server's
// requests are served in arrival order and wait as tasks, not by trying the file lock again and again.
/// The turns of this server's control requests, one gate per run with a request in flight.
///
/// A run's gate lives only while a request for it holds or waits for its turn, so the map holds at most one entry per
/// open control request.
#[derive(Debug, Default)]
pub(crate) struct Turns {
  /// The gate of each run with a request holding or waiting for its turn.
  gates: Mutex<HashMap<Key, Arc<tokio::sync::Mutex<()>>>>,
}

impl Turns {
  /// A place in `run`'s queue: the turn is not taken yet.
  pub(super) fn enter(&self, run: Key) -> Turn<'_> {
    let gate = Arc::clone(
      self
        .gates
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(run)
        .or_default(),
    );

    Turn {
      turns: self,
      run,
      gate: Some(gate),
      held: None,
    }
  }
}

/// One control request's place in its run's queue, and its turn once taken; leaving it frees both.
#[derive(Debug)]
pub(super) struct Turn<'a> {
  /// The turns it belongs to.
  turns: &'a Turns,
  /// The run.
  run: Key,
  /// The run's gate; `None` only while it is dropped.
  gate: Option<Arc<tokio::sync::Mutex<()>>>,
  /// The turn, once taken.
  held: Option<OwnedMutexGuard<()>>,
}

impl Turn<'_> {
  /// Waits for the turn, at most until the control wait that began at `started` ends; the 504 or the 503 otherwise.
  pub(super) async fn take(&mut self, shared: &Shared, request: Request, started: Instant) -> Result<(), Response> {
    let Some(gate) = self.gate.clone() else {
      return Err(Response::error(500, "a control turn was taken twice"));
    };
    let left = shared.limits.control_wait.saturating_sub(started.elapsed());

    tokio::select! {
      biased;
      () = shared.cancel.cancelled() => Err(Response::error(503, "the server is stopping")),
      taken = tokio::time::timeout(left, gate.lock_owned()) => match taken {
        Ok(held) => {
          self.held = Some(held);

          Ok(())
        }
        // Never sent: its turn did not come in time, which `control::send` reports as request 0.
        Err(_) => Err(Response::error(
          504,
          &not_acknowledged(self.run, request, 0, started).to_string(),
        )),
      },
    }
  }
}

impl Drop for Turn<'_> {
  fn drop(&mut self) {
    // The turn and this place go first, so a gate no other request holds is the map's alone.
    drop(self.held.take());
    drop(self.gate.take());

    let mut gates = self.turns.gates.lock().unwrap_or_else(PoisonError::into_inner);

    if gates.get(&self.run).is_some_and(|gate| Arc::strong_count(gate) == 1) {
      gates.remove(&self.run);
    }
  }
}

/// The trainer's turn, kept by a request whose answer is awaited.
///
/// Giving the turn up closes the trainer's lock file, a file call, so it always happens on the call lane: awaited by
/// [`release`](Self::release) once the answer is decided, and handed to the lane unawaited when the request's task is
/// dropped first (its client went away).
#[derive(Debug)]
pub(super) struct Kept {
  /// The request and its turn; `None` once given up.
  held: Option<Held>,
}

impl Kept {
  /// Keeps `held`'s turn.
  pub(super) fn new(held: Held) -> Self {
    Self { held: Some(held) }
  }

  /// The request's id.
  pub(super) fn id(&self) -> u64 {
    self.held.as_ref().map_or(0, Held::id)
  }

  /// Gives the turn up and waits until the lock file is closed, so the next request finds the turn free.
  pub(super) async fn release(mut self) {
    let Some(held) = self.held.take() else {
      return;
    };

    // Never fired: the close is one short file call, and it runs even while the server stops.
    let never = Cancel::new();

    // Only the close matters, not its report: a lane that is gone closed the file where the task was refused.
    let _ = the_io::blocking(Lane::Call, &never, move |_| drop(held)).await;
  }
}

impl Drop for Kept {
  fn drop(&mut self) {
    let Some(held) = self.held.take() else {
      return;
    };

    // The task starts when it is made, so the file is closed on the lane although nobody waits for it.
    drop(the_io::blocking(Lane::Call, &Cancel::new(), move |_| drop(held)));
  }
}
