//! The completer: one thread per process that hands each finished Task to its loop, and the queue it reads.

use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver, RecvTimeoutError, TrySendError};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use the::store::io::Permit;

use super::process::{Done, Live, Process, lock};
use super::{DRAIN_EVERY, Deliver};
use crate::logging::drain;

/// `deliver`, the callback the loop runs to resolve a Task's futures, made once.
static DELIVER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// Resolves a Task's futures on its loop's thread: `result` unless already done (an awaiting task was cancelled),
/// and `stopped` always.
#[pyfunction]
fn deliver(result: &Bound<'_, PyAny>, stopped: &Bound<'_, PyAny>, ok: bool, value: &Bound<'_, PyAny>) -> PyResult<()> {
  if !result.call_method0("done")?.is_truthy()? {
    if ok {
      result.call_method1("set_result", (value,))?;
    } else {
      result.call_method1("set_exception", (value,))?;
    }
  }

  if !stopped.call_method0("done")?.is_truthy()? {
    stopped.call_method1("set_result", (stopped.py().None(),))?;
  }

  Ok(())
}

/// Pushes a finished job onto the completion queue, never waiting.
pub(super) fn complete(process: &'static Process, slot: u64, outcome: PyResult<Deliver>, permit: Permit<'static>) {
  let done = Done { slot, outcome, permit };

  match process.done.try_send(done) {
    Ok(()) => {}
    Err(TrySendError::Full(lost)) => {
      debug_assert!(
        false,
        "the completion queue holds one item per admitted Task, so it is never full"
      );
      tracing::error!(target: "the_py::task", slot, "the completion queue was full; a Task's result is lost");
      std::mem::forget(lost.outcome);
    }
    Err(TrySendError::Disconnected(lost)) => {
      tracing::error!(target: "the_py::task", slot, "the completer is gone; a Task's result is lost");
      std::mem::forget(lost.outcome);
    }
  }
}

/// Starts the completer, once per process.
///
/// # Errors
///
/// `RuntimeError` if its thread cannot be started.
pub(super) fn start_completer(process: &'static Process) -> PyResult<()> {
  if process.completer.swap(true, Ordering::SeqCst) {
    return Ok(());
  }

  // The thread takes the receiving end itself, so a thread that cannot start leaves it for the next try.
  std::thread::Builder::new()
    .name("the-completer".to_owned())
    .spawn(move || {
      if let Some(inbox) = lock(&process.inbox).take() {
        completer(process, &inbox);
      }
    })
    .map(|_| ())
    .map_err(|error| {
      process.completer.store(false, Ordering::SeqCst);
      PyRuntimeError::new_err(format!("cannot start the Task completer: {error}"))
    })
}

/// The completer: resolves each finished Task on its loop, and forwards queued records while anything is live.
fn completer(process: &'static Process, inbox: &Receiver<Done>) {
  loop {
    match inbox.recv_timeout(DRAIN_EVERY) {
      Ok(done) => resolve(process, done),
      Err(RecvTimeoutError::Timeout) => {
        // The queue is looked at first: a tick with nothing to forward never takes the interpreter.
        if process.busy() && !process.logs.is_empty() {
          let _ = Python::try_attach(|py| {
            debug_assert!(!the::store::io::on_runtime(), "the completer is a plain thread");
            drain(py);
          });
        }
      }
      Err(RecvTimeoutError::Disconnected) => return,
    }
  }
}

/// Schedules the delivery of one finished Task on its loop, then gives its admission back.
///
/// A closed loop drops the result and fires the job's `Cancel`; so does a finalizing interpreter, which also leaves
/// the Task's Python objects alone.
fn resolve(process: &'static Process, done: Done) {
  let Done { slot, outcome, permit } = done;
  let mut outcome = Some(outcome);

  let attached = Python::try_attach(|py| {
    debug_assert!(!the::store::io::on_runtime(), "the completer is a plain thread");

    drain(py);

    if let Some(outcome) = outcome.take() {
      schedule(py, process, slot, outcome);
    }

    drain(py);
  });

  if attached.is_none() {
    // The interpreter is going: nothing can be decref'd or told, so the objects are left as they are.
    if let Some(live) = lock(&process.live).remove(&slot) {
      let Live {
        cancel,
        event_loop,
        result,
        stopped,
        ..
      } = live;

      cancel.cancel();
      std::mem::forget((event_loop, result, stopped));
    }

    std::mem::forget(outcome);
  }

  drop(permit);
  process.emptied.notify_all();
}

/// Hands one Task's outcome to its loop through `call_soon_threadsafe`.
fn schedule(py: Python<'_>, process: &'static Process, slot: u64, outcome: PyResult<Deliver>) {
  let Some(live) = lock(&process.live).remove(&slot) else {
    return;
  };

  let (ok, value) = match outcome.and_then(|deliver| deliver(py)) {
    Ok(value) => (true, value),
    Err(error) => (false, error.into_value(py).into_any()),
  };

  let scheduled = DELIVER
    .get_or_try_init(py, || {
      Ok::<_, PyErr>(wrap_pyfunction!(deliver, py)?.into_any().unbind())
    })
    .and_then(|callback| {
      live.event_loop.call_method1(
        py,
        "call_soon_threadsafe",
        (callback, &live.result, &live.stopped, ok, value),
      )
    });

  if let Err(error) = scheduled {
    live.cancel.cancel();

    if !error.is_instance_of::<PyRuntimeError>(py) {
      error.write_unraisable(py, None);
    }

    if !process.warned.swap(true, Ordering::SeqCst) {
      tracing::warn!(
        target: "the_py::task",
        task = live.what,
        "a Task's event loop was closed before its result arrived; the result is dropped"
      );
    }
  }
}
