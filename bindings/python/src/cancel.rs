//! `thought_embeddings.Cancel`, and long jobs run on a worker thread while the calling thread waits, checking for
//! Ctrl-C every [`POLL`].
//!
//! On an interrupt the job's [`Cancel`] fires and the wait goes on until the job has stopped, so nothing is left
//! half-written behind the caller. The engine calls (`build`, `fetch`, `verify`) and the index lookups, which may
//! verify every artifact of a dataset, all run through [`run_cancellable`]. A call given a [`PyCancel`] runs on a
//! child of it ([`job_cancel`]), so firing the caller's stops the call, and Ctrl-C stops only the call.

use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use the::store::Cancel;

use crate::logging::drain;

// Short enough that Ctrl-C feels immediate, long enough that the waiting thread costs nothing.
/// How long the waiting thread blocks on the worker's result before it checks for a pending signal.
pub(crate) const POLL: Duration = Duration::from_millis(150);

/// Waits for a cancelled job to stop, so nothing is left half-written behind the caller.
///
/// A second Ctrl-C abandons the wait: the worker then finishes its current stage in the background, and its staging
/// directory is swept by the next run. A job that had already finished when the interrupt landed is logged, since its
/// work stands (a build's artifacts and pins stay published) although the caller sees `KeyboardInterrupt`.
///
/// `what` names the job in the log, such as `build`. The interpreter is released between signal checks.
///
/// Returns `true` once the worker has sent its result or gone, so joining it cannot block. Returns `false` if a
/// second signal abandoned the wait.
fn wait_after_cancel<T, E>(py: Python<'_>, what: &str, mut inbox: Receiver<Result<T, E>>) -> bool
where
  T: Send + 'static,
  E: Send + 'static,
{
  loop {
    let (next, returned) = py.detach(move || (inbox.recv_timeout(POLL), inbox));
    inbox = returned;

    match next {
      Ok(Ok(_)) => {
        // Named under `the_py` so the event reaches the Python logger `thought_embeddings.py.cancel`. Worded for
        // every job, since a read-only lookup ends here too.
        tracing::info!(
          target: "the_py::cancel",
          job = what,
          "the job had already finished before the interrupt, so its work stands"
        );

        return true;
      }
      Ok(Err(_)) | Err(RecvTimeoutError::Disconnected) => return true,
      Err(RecvTimeoutError::Timeout) => {
        if py.check_signals().is_err() {
          return false;
        }
      }
    }
  }
}

/// Runs `job` on a worker thread while this thread waits, checking for Ctrl-C every [`POLL`].
///
/// On an interrupt it fires `cancel`, the token `job` watches, waits for the job to stop (see [`wait_after_cancel`])
/// and re-raises. The interpreter is released while waiting, so other Python threads run. Signals are checked on the
/// thread that called, which is where Python delivers them.
///
/// `what` names the worker thread and the messages. `raise` turns the job's error into a Python exception. `job`
/// owns everything it reads, since it may outlive an abandoned wait.
///
/// # Errors
///
/// - The `KeyboardInterrupt` (or whatever the signal handler raised) if the wait was interrupted.
/// - `RuntimeError` if the worker thread cannot be started or dies without a result (a panic).
/// - The job's own error, mapped by `raise`.
pub(crate) fn run_cancellable<T, E, F>(
  py: Python<'_>,
  what: &'static str,
  cancel: &Cancel,
  raise: fn(E) -> PyErr,
  job: F,
) -> PyResult<T>
where
  T: Send + 'static,
  E: Send + 'static,
  F: FnOnce() -> Result<T, E> + Send + 'static,
{
  let (outbox, mut inbox) = mpsc::sync_channel(1);

  let worker = std::thread::Builder::new()
    .name(format!("the-{what}"))
    .spawn(move || {
      // The receiver only goes away if the waiting thread is gone too; nothing is left to tell.
      let _ = outbox.send(job());
    })
    .map_err(|error| PyRuntimeError::new_err(format!("cannot start the {what} thread: {error}")))?;

  let outcome = loop {
    let (next, returned) = py.detach(move || (inbox.recv_timeout(POLL), inbox));
    inbox = returned;

    match next {
      Ok(result) => break Ok(result),
      Err(RecvTimeoutError::Timeout) => {
        // Records the job's named threads queued reach Python here, in order, while the job runs.
        drain(py);

        if let Err(interrupt) = py.check_signals() {
          cancel.cancel();

          if wait_after_cancel(py, what, inbox) {
            // The worker has sent its result, so joining does not wait on work.
            let _ = py.detach(|| worker.join());
          }

          drain(py);

          return Err(interrupt);
        }
      }
      Err(RecvTimeoutError::Disconnected) => {
        break Err(PyRuntimeError::new_err(format!(
          "the {what} thread stopped without a result"
        )));
      }
    }
  };

  // The thread has sent its result (or died), so joining does not wait on work.
  let _ = py.detach(|| worker.join());
  drain(py);

  outcome?.map_err(raise)
}

/// A flag that stops the calls it is passed to: fire it from any thread, or from a callback, and they end early.
///
/// A long call given `cancel=` runs on a child of it, so firing it stops the call, while Ctrl-C during the call fires
/// only the call's own child and never a `Cancel` other calls share. A stopped call raises what it raises when
/// interrupted (a store cancellation is `StoreError`). Once fired, a `Cancel` stays fired.
///
/// Example:
///     >>> shared = thought_embeddings.Cancel()
///     >>> job = shared.child()
///     >>> shared.cancel()
///     >>> job.cancelled, shared.cancelled
///     (True, True)
#[pyclass(module = "thought_embeddings", name = "Cancel", frozen)]
pub(crate) struct PyCancel {
  /// The flag itself, shared with every clone handed to a job.
  pub(crate) inner: Cancel,
}

#[pymethods]
impl PyCancel {
  /// Creates a flag that is not fired.
  ///
  /// Example:
  ///     >>> thought_embeddings.Cancel().cancelled
  ///     False
  #[new]
  fn new() -> Self {
    Self { inner: Cancel::new() }
  }

  /// Fires the flag: every call running on it, or on a child of it, stops; firing it again does nothing more.
  ///
  /// Example:
  ///     >>> cancel = thought_embeddings.Cancel()
  ///     >>> cancel.cancel()
  ///     >>> cancel.cancelled
  ///     True
  fn cancel(&self) {
    self.inner.cancel();
  }

  /// Whether the flag, or its parent, has fired; once True, it stays True.
  #[getter]
  fn cancelled(&self) -> bool {
    self.inner.is_cancelled()
  }

  /// A new flag that fires when this one does; firing the child leaves this one alone.
  ///
  /// Returns:
  ///     The child; already fired when this one is.
  ///
  /// Example:
  ///     >>> parent = thought_embeddings.Cancel()
  ///     >>> parent.child().cancel()
  ///     >>> parent.cancelled
  ///     False
  fn child(&self) -> Self {
    Self {
      inner: self.inner.child(),
    }
  }

  /// The flag as Python would spell it, with whether it has fired.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> thought_embeddings.Cancel()
  ///     Cancel(cancelled=False)
  fn __repr__(&self) -> String {
    let fired = if self.inner.is_cancelled() { "True" } else { "False" };

    format!("Cancel(cancelled={fired})")
  }
}

/// The token one call runs on: a child of `given`, so the call's own interrupt never fires the caller's flag; a fresh
/// token when none was given.
pub(crate) fn job_cancel(given: Option<&PyCancel>) -> Cancel {
  given.map_or_else(Cancel::new, |given| given.inner.child())
}
