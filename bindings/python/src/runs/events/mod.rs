//! [`PyEvents`], a run's events as an iterator (sync and async), and [`PyEvent`], one of them.
//!
//! Without `follow` the events are read once. With it, a reader thread follows the run with one [`RunFollower`], which
//! reads only what was written since its last read, and puts each batch of new events on a [`Queue`] of at most
//! `QUEUE` events. `__next__` waits on the queue with the interpreter released, checking for Ctrl-C every [`POLL`];
//! `__anext__` waits on the async runtime, holding no thread. The thread stops when the run stops being written, when
//! the iterator is dropped (which fires the thread's [`Cancel`]), or when a read fails, which the iterator then raises.

mod event;
mod filter;
mod follow;
mod next;
mod queue;
mod read;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyRuntimeError, PyStopAsyncIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use the::runs::RunReader;
use the::store::{Cancel, Key, Store};

use crate::cancel::POLL;
use crate::runs::job::Job;
use crate::runs::to_py_runs;
use crate::view::array;
pub(crate) use event::PyEvent;
pub(crate) use filter::EventFilter;
use follow::follow_run;
use queue::{Queue, Taken};
use read::{Read, columns, read};

/// Where an iterator takes its next event: a list read once, or a follower's queue.
enum Feed {
  /// The events, read once.
  Once(Mutex<VecDeque<Read>>),
  /// The follower's queue; an error ends it.
  Follow(Arc<Queue>),
}

/// A run's events, in sequence order; with `follow`, new ones as they are written.
///
/// It iterates with `for` and with `async for`; an `async for` holds no thread while it waits.
///
/// Example:
///     >>> events = run.events(kinds=['scalars'])
///     >>> all(event.kind == 'scalars' for event in events)
///     True
#[pyclass(name = "Events", module = "thought_embeddings.runs", frozen)]
pub(crate) struct PyEvents {
  /// Where the next event comes from.
  feed: Feed,
  /// How long to wait for each next event; no limit when `None`.
  timeout: Option<Duration>,
  /// Fired when the iterator is dropped, so a following reader thread stops at once.
  stop: Cancel,
}

impl Drop for PyEvents {
  fn drop(&mut self) {
    self.stop.cancel();
  }
}

impl PyEvents {
  /// The events of `reader` that `filter` admits, converted with the interpreter released.
  ///
  /// # Errors
  ///
  /// `RunsError` when a line does not encode.
  pub(crate) fn listed(py: Python<'_>, reader: &Arc<RunReader>, filter: &EventFilter) -> PyResult<Self> {
    let (reader, filter) = (Arc::clone(reader), filter.clone());

    let found = py.detach(move || -> PyResult<VecDeque<Read>> {
      reader
        .lines()
        .iter()
        .filter(|line| filter.admits(line))
        .map(read)
        .collect::<Result<_, _>>()
        .map_err(super::refuse)
    })?;

    Ok(Self {
      feed: Feed::Once(Mutex::new(found)),
      timeout: None,
      stop: Cancel::new(),
    })
  }

  /// The events of `run` in `store` that `filter` admits; with `follow`, a reader thread feeds new ones while the
  /// run is live or `job` still trains it.
  ///
  /// # Errors
  ///
  /// The errors of reading the run, for a read once; `RuntimeError` when the reader thread cannot start.
  pub(crate) fn start(
    py: Python<'_>,
    store: Store,
    run: Key,
    filter: EventFilter,
    follow: bool,
    timeout: Option<Duration>,
    job: Option<Arc<Job>>,
  ) -> PyResult<Self> {
    if !follow {
      let reader = py
        .detach(move || the::runs::open(&store, &run.to_hex()))
        .map_err(to_py_runs)?;

      return Self::listed(py, &Arc::new(reader), &filter);
    }

    let stop = Cancel::new();
    let queue = Arc::new(Queue::default());
    let (feed, watch) = (Arc::clone(&queue), stop.clone());

    std::thread::Builder::new()
      .name("the-events".to_owned())
      .spawn(move || {
        follow_run(&store, &run, &filter, job.as_deref(), &feed, &watch);

        tracing::debug!(target: "the_py::events", run = %run.to_hex(), "stopped following the run");
      })
      .map_err(|error| PyRuntimeError::new_err(format!("cannot start the events thread: {error}")))?;

    Ok(Self {
      feed: Feed::Follow(queue),
      timeout,
      stop,
    })
  }
}

#[pymethods]
impl PyEvents {
  /// The iterator itself.
  ///
  /// Returns:
  ///     This iterator.
  fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
    slf
  }

  /// The next event, waiting with the interpreter released when following.
  ///
  /// Returns:
  ///     The event, or None at the end.
  ///
  /// Raises:
  ///     RunsError: The run could not be read.
  ///     KeyboardInterrupt: The wait was interrupted.
  fn __next__(&self, py: Python<'_>) -> PyResult<Option<PyEvent>> {
    let queue = match &self.feed {
      Feed::Once(found) => {
        let next = found.lock().unwrap_or_else(PoisonError::into_inner).pop_front();

        return Ok(next.map(|read| PyEvent { inner: Arc::new(read) }));
      }
      Feed::Follow(queue) => queue,
    };

    let started = Instant::now();

    loop {
      match py.detach(|| queue.wait(POLL)) {
        Taken::Event(read) => return Ok(Some(PyEvent { inner: Arc::new(read) })),
        Taken::End => return Ok(None),
        Taken::Failed(message) => return Err(super::refuse(message)),
        Taken::Empty => {
          if self.timeout.is_some_and(|timeout| started.elapsed() >= timeout) {
            return Ok(None);
          }

          py.check_signals()?;
        }
      }
    }
  }

  /// The iterator itself, for `async for`.
  ///
  /// Returns:
  ///     This iterator.
  fn __aiter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
    slf
  }

  /// The next event, as a future of the running loop: resolved at once when one is on hand.
  ///
  /// While following, the wait holds no thread; `timeout` ends the iteration after that many seconds with no event.
  ///
  /// Returns:
  ///     A future resolved with the event.
  ///
  /// Raises:
  ///     StopAsyncIteration: The events are all read, or the wait for the next one timed out.
  ///     RunsError: The run could not be read.
  ///     RuntimeError: No event loop is running in this thread.
  fn __anext__<'py>(&self, py: Python<'py>) -> PyResult<next::Next<'py>> {
    let next = match &self.feed {
      Feed::Once(found) => {
        let event_loop = py.import("asyncio")?.call_method0("get_running_loop")?;
        let next = found.lock().unwrap_or_else(PoisonError::into_inner).pop_front();

        let Some(read) = next else {
          return Err(PyStopAsyncIteration::new_err(()));
        };

        next::completed(
          &event_loop,
          Bound::new(py, PyEvent { inner: Arc::new(read) })?.into_any(),
        )?
      }
      Feed::Follow(queue) => next::following(py, queue, &self.stop, self.timeout)?,
    };

    Ok(next::Next(next))
  }

  /// The events not yet yielded, as columns: one crossing for the whole list.
  ///
  /// The arrays are read-only: `seq` (uint64), `t` (float64, Unix seconds), `u` (uint64), `kind` (uint8, an index
  /// into `EVENT_KINDS`), `attempt` (uint32) and `lost` (bool).
  ///
  /// Returns:
  ///     The columns by name, each as long as the events left.
  ///
  /// Raises:
  ///     ValueError: The iterator follows a live run, which has no end to make columns of.
  ///
  /// Example:
  ///     >>> table = run.read().events().table()
  ///     >>> len(table['seq']) == len(list(run.events()))
  ///     True
  #[pyo3(signature = () -> "dict[str, numpy.typing.NDArray[typing.Any]]")]
  fn table<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let Feed::Once(found) = &self.feed else {
      return Err(PyValueError::new_err(
        "table() reads a finished list; use `run.read().events().table()`",
      ));
    };

    let columns = Arc::new(columns(found.lock().unwrap_or_else(PoisonError::into_inner).iter()));
    let flags = array(py, &columns, |columns| Ok(columns.lost.as_slice()), &[])?;
    let lost = flags
      .into_pyobject(py)?
      .call_method1("view", (py.import("numpy")?.getattr("bool_")?,))?;

    let table = PyDict::new(py);
    table.set_item("seq", array(py, &columns, |columns| Ok(columns.seq.as_slice()), &[])?)?;
    table.set_item("t", array(py, &columns, |columns| Ok(columns.t.as_slice()), &[])?)?;
    table.set_item("u", array(py, &columns, |columns| Ok(columns.u.as_slice()), &[])?)?;
    table.set_item("kind", array(py, &columns, |columns| Ok(columns.kind.as_slice()), &[])?)?;
    table.set_item(
      "attempt",
      array(py, &columns, |columns| Ok(columns.attempt.as_slice()), &[])?,
    )?;
    table.set_item("lost", lost)?;

    Ok(table)
  }
}
