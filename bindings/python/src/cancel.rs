//! Runs a long job on a worker thread while the calling thread waits, checking for Ctrl-C every [`POLL`].
//!
//! On an interrupt the job's [`Cancel`] fires and the wait goes on until the job has stopped, so nothing is left
//! half-written behind the caller. The engine calls (`build`, `fetch`, `verify`) and the index lookups, which may
//! verify every artifact of a dataset, all run through [`run_cancellable`].

use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::time::Duration;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use the::store::Cancel;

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
        if let Err(interrupt) = py.check_signals() {
          cancel.cancel();

          if wait_after_cancel(py, what, inbox) {
            // The worker has sent its result, so joining does not wait on work.
            let _ = py.detach(|| worker.join());
          }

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

  outcome?.map_err(raise)
}
