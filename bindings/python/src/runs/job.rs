//! [`Job`]: training on a thread of the extension that outlives the call which started it.
//!
//! A job runs one run (or a matrix's workers) to its end. It says once what it trains (the key and name, before the
//! first update) and once how it ended. Python waits on it with the interpreter released and checks for Ctrl-C every
//! [`POLL`]; an interrupt while waiting fires the job's [`Cancel`], which the run takes as a stop: it finishes the
//! update in flight, publishes a state, and only then does the wait raise `KeyboardInterrupt`.

use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use the::store::{Cancel, Key};
use the::train::Recipe;

use super::signal::Sender;
use crate::cancel::POLL;
use crate::logging::drain;

/// What a job says once it knows: the run's key, name and recipe.
#[derive(Clone)]
pub(crate) struct Started {
  /// The run's key.
  pub(crate) key: Key,
  /// The run's name.
  pub(crate) name: String,
  /// The recipe it trains.
  pub(crate) recipe: Recipe,
}

/// How a job ended, as the run it trained reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ended {
  /// The run (or every run of the matrix) is finished.
  Finished,
  /// A stop was asked, by a request or an interrupt; what was kept stays in the store.
  Stopped,
}

/// What the job has said so far.
#[derive(Default)]
struct Said {
  /// What it trains, once known.
  started: Option<Started>,
  /// How it ended, once it has.
  ended: Option<PyResult<Ended>>,
  /// The awaits to ring when it ends.
  waiters: Vec<Sender<()>>,
}

/// Training on a thread of its own, with what it has said so far.
pub(crate) struct Job {
  /// The token the run watches: set, it is a stop.
  cancel: Cancel,
  /// What it has said.
  said: Mutex<Said>,
  /// Rung whenever it says something.
  rung: Condvar,
}

impl Job {
  /// Starts `work` on a thread named `the-<what>`; `work` reports what it trains through [`Job::start`] and returns
  /// how it ended.
  ///
  /// # Errors
  ///
  /// `RuntimeError` if the thread cannot be started.
  pub(crate) fn spawn(
    what: &str,
    work: impl FnOnce(&Arc<Self>, &Cancel) -> PyResult<Ended> + Send + 'static,
  ) -> PyResult<Arc<Self>> {
    let job = Arc::new(Self {
      cancel: Cancel::new(),
      said: Mutex::new(Said::default()),
      rung: Condvar::new(),
    });
    let mine = Arc::clone(&job);

    std::thread::Builder::new()
      .name(format!("the-{what}"))
      .spawn(move || {
        let cancel = mine.cancel.clone();
        let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&mine, &cancel)))
          .unwrap_or_else(|_| Err(PyRuntimeError::new_err("the training thread panicked")));

        mine.end(ended);
      })
      .map_err(|error| PyRuntimeError::new_err(format!("cannot start the {what} thread: {error}")))?;

    Ok(job)
  }

  /// What the job has said, the lock held only while it is read.
  fn said(&self) -> MutexGuard<'_, Said> {
    self.said.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
  }

  /// Says what the job trains.
  pub(crate) fn start(&self, started: Started) {
    self.said().started = Some(started);
    self.rung.notify_all();
  }

  /// Says how the job ended, and rings every await registered on it.
  fn end(&self, ended: PyResult<Ended>) {
    let waiters = {
      let mut said = self.said();
      said.ended = Some(ended);

      std::mem::take(&mut said.waiters)
    };

    self.rung.notify_all();

    for waiter in waiters {
      waiter.send(());
    }
  }

  /// Rings `waiter` when the job ends: at once if it already has. Awaits that were given up are dropped here.
  pub(crate) fn notify(&self, waiter: Sender<()>) {
    let mut said = self.said();

    if said.ended.is_some() {
      drop(said);
      waiter.send(());

      return;
    }

    said.waiters.retain(|waiting| !waiting.is_closed());
    said.waiters.push(waiter);
  }

  /// Asks the job to stop, as an interrupt would: the run finishes its update and publishes a state.
  pub(crate) fn stop(&self) {
    self.cancel.cancel();
  }

  /// What the job trains, once it has said.
  pub(crate) fn started(&self) -> Option<Started> {
    self.said().started.clone()
  }

  /// Whether the job has ended.
  pub(crate) fn has_ended(&self) -> bool {
    self.said().ended.is_some()
  }

  /// How the job ended, once it has; its error is handed out again on every call.
  pub(crate) fn ended(&self, py: Python<'_>) -> Option<PyResult<Ended>> {
    self.said().ended.as_ref().map(|ended| match ended {
      Ok(ended) => Ok(*ended),
      Err(error) => Err(error.clone_ref(py)),
    })
  }

  /// Blocks up to [`POLL`] for the job to say something `until` accepts; whether it has.
  fn rest(&self, until: fn(&Said) -> bool) -> bool {
    let said = self.said();
    let (said, _) = self
      .rung
      .wait_timeout_while(said, POLL, |said| !until(said))
      .unwrap_or_else(std::sync::PoisonError::into_inner);

    until(&said)
  }

  /// Waits, with the interpreter released, until `until` holds or `timeout` passes; whether it holds.
  ///
  /// Ctrl-C while waiting stops the job and waits for it to end (a second Ctrl-C abandons that wait), then raises.
  ///
  /// # Errors
  ///
  /// The `KeyboardInterrupt` (or whatever the signal handler raised) if the wait was interrupted.
  fn wait_for(&self, py: Python<'_>, until: fn(&Said) -> bool, timeout: Option<Duration>) -> PyResult<bool> {
    let started = Instant::now();

    loop {
      let done = py.detach(|| self.rest(until));

      // Records the job's threads queued reach Python here, in order, while it trains and before the wait returns.
      drain(py);

      if done {
        return Ok(true);
      }

      if timeout.is_some_and(|timeout| started.elapsed() >= timeout) {
        return Ok(false);
      }

      if let Err(interrupt) = py.check_signals() {
        self.stop();

        // The run publishes its state before it ends; a second interrupt leaves it to finish in the background.
        while !py.detach(|| self.rest(|said| said.ended.is_some())) {
          drain(py);

          if py.check_signals().is_err() {
            break;
          }
        }

        drain(py);

        return Err(interrupt);
      }
    }
  }

  /// Waits until the job has said what it trains, or has ended without saying.
  ///
  /// # Errors
  ///
  /// As [`Job::wait_for`].
  pub(crate) fn wait_started(&self, py: Python<'_>) -> PyResult<()> {
    self.wait_for(py, |said| said.started.is_some() || said.ended.is_some(), None)?;

    Ok(())
  }

  /// Waits until the job ends or `timeout` passes; whether it ended.
  ///
  /// # Errors
  ///
  /// As [`Job::wait_for`].
  pub(crate) fn wait_ended(&self, py: Python<'_>, timeout: Option<Duration>) -> PyResult<bool> {
    self.wait_for(py, |said| said.ended.is_some(), timeout)
  }
}
