//! The native `Task`: a long call started from asyncio, whose body runs on a Task thread or on the async runtime and
//! whose result one completer thread hands to the loop; the process state behind it, and the exit hook.
//!
//! A `start_<name>` call takes the running loop, makes two of its futures (`result`, `stopped`), records the Task in
//! the live table and spawns on the runtime a future that waits for a [`TASKS`] permit, then (for a Task thread) for
//! a thread permit, then runs. No Python object ever reaches the runtime or a Task thread: a job carries its slot id.
//! The finished job pushes its outcome onto the completion queue without waiting; the completer attaches, removes the
//! slot and schedules the delivery with `loop.call_soon_threadsafe`.
//!
//! The first Task, or the first training job watched, registers one `atexit` callback: it fires every live Task's
//! `Cancel`, stops every watched job, waits for them (the interpreter released) up to [`EXIT_LIMIT`], then calls
//! [`the::close`] once per store a job publishes from.

mod completer;
mod exit;
mod process;
mod threads;

use std::future::Future;
use std::sync::atomic::Ordering;
use std::time::Duration;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use the::store::io::Permit;
use the::store::{Cancel, StoreError};

use crate::cancel::run_cancellable;
use crate::convert::to_python;

pub(crate) use exit::watch_job;
pub(crate) use process::process;

use completer::{complete, start_completer};
use exit::hook_exit;
use process::{Live, Process, Work, lock};
use threads::hand;

// Each queued result holds one of these, so the completion queue (of the same capacity) can never be full.
/// Tasks admitted at once in a process; the rest wait on the runtime, holding no thread.
pub(crate) const TASKS: usize = 256;

/// How often the completer forwards queued log records while a Task or a watched job is live.
const DRAIN_EVERY: Duration = Duration::from_millis(100);

/// One budget at exit for waiting on live work and for [`the::close`] together.
const EXIT_LIMIT: Duration = Duration::from_secs(30);

/// Turns a finished job's value into the Python object its call returns, under the interpreter.
pub(crate) type Deliver = Box<dyn FnOnce(Python<'_>) -> PyResult<Py<PyAny>> + Send>;

/// A Task thread's body: the call's work, given its `Cancel`.
type Body = Box<dyn FnOnce(&Cancel) -> PyResult<Deliver> + Send>;

/// The error a Task admitted with a fired `Cancel` resolves with: the store's cancellation.
fn cancelled() -> PyErr {
  crate::store::to_py(StoreError::Cancelled)
}

/// A JSON record as the Python object its call returns.
pub(crate) fn json(record: serde_json::Value) -> Deliver {
  Box::new(move |py| Ok(to_python(py, &record)?.unbind()))
}

/// A serialisable result as the Python object its call returns, converted on delivery with no JSON tree between.
pub(crate) fn plain<T: serde::Serialize + Send + 'static>(value: T) -> Deliver {
  Box::new(move |py| Ok(crate::convert::plain(py, &value)?.unbind()))
}

/// Runs `body` as a sync call does: on a worker thread through [`run_cancellable`], then delivered on this thread.
///
/// # Errors
///
/// As [`run_cancellable`], and the body's own error.
pub(crate) fn run_body<F>(py: Python<'_>, what: &'static str, cancel: &Cancel, body: F) -> PyResult<Py<PyAny>>
where
  F: FnOnce(&Cancel) -> PyResult<Deliver> + Send + 'static,
{
  let job = cancel.clone();
  let deliver = run_cancellable(py, what, cancel, std::convert::identity, move || body(&job))?;

  deliver(py)
}

/// A long call started from asyncio: its result and its stop, as futures of the loop it was started on.
///
/// A `start_<name>` call returns one at once; the call's body runs off the loop and the result arrives on the loop's
/// thread. To stop it, fire the `Cancel` passed in. A Task belongs to the process that started it: a forked child
/// never sees its parent's Tasks complete.
///
/// Example:
///     >>> async def main():
///     ...     task = _native.ingest.start_source_index(store, 'zuco1')
///     ...     return (await task.result())['dataset']
///     >>> asyncio.run(main())
///     'zuco1'
#[pyclass(module = "thought_embeddings._native", name = "Task", frozen)]
pub(crate) struct PyTask {
  /// The call's name.
  what: &'static str,
  /// Its slot in the live table.
  slot: u64,
  /// Resolved with the call's value or error.
  result: Py<PyAny>,
  /// Resolved once the job has stopped.
  stopped: Py<PyAny>,
}

#[pymethods]
impl PyTask {
  /// The call's value, or its error, once the job has ended.
  ///
  /// Returns:
  ///     An `asyncio.Future` of the loop the Task was started on; the same future on every call.
  #[pyo3(signature = () -> "typing.Awaitable[object]")]
  fn result(&self, py: Python<'_>) -> Py<PyAny> {
    self.result.clone_ref(py)
  }

  /// Resolves once the job has stopped, whether or not anything awaits its result.
  ///
  /// Returns:
  ///     An `asyncio.Future` of the loop the Task was started on, resolved with None; the same future on every call.
  #[pyo3(signature = () -> "typing.Awaitable[None]")]
  fn stopped(&self, py: Python<'_>) -> Py<PyAny> {
    self.stopped.clone_ref(py)
  }

  /// The Task's call and slot.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!("Task({}, slot={})", self.what, self.slot)
  }
}

/// Takes the running loop, makes the Task's two futures and records it as live.
///
/// # Errors
///
/// `RuntimeError` outside a running loop, or if the completer or the exit hook cannot be set up.
fn begin(py: Python<'_>, what: &'static str, cancel: &Cancel) -> PyResult<(&'static Process, PyTask)> {
  let event_loop = py.import("asyncio")?.call_method0("get_running_loop")?;
  let result = event_loop.call_method0("create_future")?;
  let stopped = event_loop.call_method0("create_future")?;

  let process = process();
  start_completer(process)?;
  hook_exit(py, process)?;

  let slot = process.next.fetch_add(1, Ordering::Relaxed);
  let live = Live {
    what,
    event_loop: event_loop.unbind(),
    result: result.clone().unbind(),
    stopped: stopped.clone().unbind(),
    cancel: cancel.clone(),
  };
  lock(&process.live).insert(slot, live);

  Ok((
    process,
    PyTask {
      what,
      slot,
      result: result.unbind(),
      stopped: stopped.unbind(),
    },
  ))
}

/// A Task whose outcome is still owed: dropped without [`Owed::pay`] (a panic on the runtime), it delivers an error,
/// so no Task waits for ever.
struct Owed {
  /// The process state.
  process: &'static Process,
  /// The Task's slot.
  slot: u64,
  /// Its admission, until paid.
  permit: Option<Permit<'static>>,
}

impl Owed {
  /// Delivers `outcome`.
  fn pay(mut self, outcome: PyResult<Deliver>) {
    if let Some(permit) = self.permit.take() {
      complete(self.process, self.slot, outcome, permit);
    }
  }

  /// The admission, for a body handed on: whoever runs it delivers the outcome.
  fn handed(mut self) -> Option<Permit<'static>> {
    self.permit.take()
  }
}

impl Drop for Owed {
  fn drop(&mut self) {
    if let Some(permit) = self.permit.take() {
      let error = PyRuntimeError::new_err("the Task stopped without a result");

      complete(self.process, self.slot, Err(error), permit);
    }
  }
}

/// Starts `body` as a Task on a Task thread, returning the Task at once.
///
/// # Errors
///
/// `RuntimeError` outside a running loop, or if the async runtime or the completer cannot start.
pub(crate) fn start_thread<F>(py: Python<'_>, what: &'static str, cancel: Cancel, body: F) -> PyResult<PyTask>
where
  F: FnOnce(&Cancel) -> PyResult<Deliver> + Send + 'static,
{
  let runtime = the::io::try_runtime().map_err(|error| PyRuntimeError::new_err(crate::error::with_causes(&error)))?;
  let (process, task) = begin(py, what, &cancel)?;
  let (slot, body): (u64, Body) = (task.slot, Box::new(body));

  // Detached: the outcome reaches the loop through the completer, never through the join handle.
  drop(runtime.spawn(async move {
    let admitted = process.tasks.acquire().await;
    let owed = Owed {
      process,
      slot,
      permit: Some(admitted),
    };

    if cancel.is_cancelled() {
      owed.pay(Err(cancelled()));

      return;
    }

    let thread = process.threads.acquire().await;

    if cancel.is_cancelled() {
      owed.pay(Err(cancelled()));

      return;
    }

    if let Some(admitted) = owed.handed() {
      hand(
        process,
        Work {
          slot,
          cancel,
          body,
          admitted,
          thread,
        },
      );
    }
  }));

  Ok(task)
}

/// Starts the future `work` makes as a Task on the async runtime, returning the Task at once.
///
/// # Errors
///
/// `RuntimeError` outside a running loop, or if the async runtime or the completer cannot start.
pub(crate) fn start_async<W, Fut>(py: Python<'_>, what: &'static str, cancel: Cancel, work: W) -> PyResult<PyTask>
where
  W: FnOnce(Cancel) -> Fut + Send + 'static,
  Fut: Future<Output = PyResult<Deliver>> + Send + 'static,
{
  let runtime = the::io::try_runtime().map_err(|error| PyRuntimeError::new_err(crate::error::with_causes(&error)))?;
  let (process, task) = begin(py, what, &cancel)?;
  let slot = task.slot;

  // Detached: the outcome reaches the loop through the completer, never through the join handle.
  drop(runtime.spawn(async move {
    let admitted = process.tasks.acquire().await;
    let owed = Owed {
      process,
      slot,
      permit: Some(admitted),
    };

    if cancel.is_cancelled() {
      owed.pay(Err(cancelled()));

      return;
    }

    let outcome = work(cancel).await;
    owed.pay(outcome);
  }));

  Ok(task)
}
