//! [`PyEvents`], a run's events as an iterator (sync and async), and [`PyEvent`], one of them.
//!
//! Without `follow` the events are read once. With it, a reader thread follows the run with one [`RunFollower`], which
//! reads only what was written since its last read, and puts each batch of new events on a [`Queue`] of at most
//! `QUEUE` events. `__next__` waits on the queue with the interpreter released, checking for Ctrl-C every [`POLL`];
//! `__anext__` waits on the async runtime, holding no thread. The thread stops when the run stops being written, when
//! the iterator is dropped (which fires the thread's [`Cancel`]), or when a read fails, which the iterator then raises.

mod next;
mod queue;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyRuntimeError, PyStopAsyncIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::Value;
use the::runs::reader::{Following, ReadLine, Source};
use the::runs::{RunFollower, RunReader};
use the::store::{Cancel, Key, Store};

use super::job::Job;
use super::to_py_runs;
use crate::cancel::POLL;
use crate::convert::{self, plain};
use crate::view::{Record, array};
use queue::{Queue, Taken};

// The follower returns as soon as something is new, so this only bounds how long one wait lasts.
/// The longest one wait of a follower for new lines.
const WAIT: Duration = Duration::from_secs(60);

/// The kinds of event a run writes, in the schema's order.
pub(crate) const EVENT_KINDS: [&str; the::runs::event::KINDS.len()] = the::runs::event::KINDS;

// `Events.table` holds each kind as its index into `EVENT_KINDS`, one byte.
const _: () = assert!(
  EVENT_KINDS.len() <= u8::MAX as usize,
  "an event kind's code must fit in one byte"
);

/// Which events an iterator yields: those after a sequence number, of some kinds.
#[derive(Clone)]
pub(crate) struct EventFilter {
  /// Only events with a larger sequence number; `None` for all.
  after: Option<u64>,
  /// Only these kinds; `None` for all.
  kinds: Option<Vec<String>>,
}

impl EventFilter {
  /// The filter for `after` (negative for all) and `kinds`.
  ///
  /// # Errors
  ///
  /// `ValueError` naming the kinds when one is not a kind.
  pub(crate) fn new(after: i64, kinds: Option<Vec<String>>) -> PyResult<Self> {
    if let Some(unknown) = kinds
      .iter()
      .flatten()
      .find(|kind| !EVENT_KINDS.contains(&kind.as_str()))
    {
      return Err(PyValueError::new_err(format!(
        "unknown event kind {unknown:?}; choose one of {}",
        EVENT_KINDS.join(", ")
      )));
    }

    Ok(Self {
      after: u64::try_from(after).ok(),
      kinds,
    })
  }

  /// Whether `line` passes.
  fn admits(&self, line: &ReadLine) -> bool {
    self.after.is_none_or(|after| line.line.seq > after)
      && self
        .kinds
        .as_ref()
        .is_none_or(|kinds| kinds.iter().any(|kind| kind == line.line.event.kind().name()))
  }
}

/// One event, read off the run's log, owned so it can cross threads.
#[derive(Clone)]
struct Read {
  /// The sequence number.
  seq: u64,
  /// Unix seconds.
  t: f64,
  /// Units done.
  u: u64,
  /// The kind.
  kind: &'static str,
  /// The line as the journal holds it.
  data: Value,
  /// The attempt that wrote it.
  attempt: u32,
  /// Whether a later attempt did its work again.
  lost: bool,
  /// Where it was read: an artifact's key, or `journal`.
  source: String,
}

/// `line` as an owned event.
///
/// # Errors
///
/// A line that does not encode, as a message.
fn read(line: &ReadLine) -> Result<Read, String> {
  let bytes = line.line.encode().map_err(|error| error.to_string())?;
  let data = serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;

  Ok(Read {
    seq: line.line.seq,
    t: line.line.t,
    u: line.line.u,
    kind: line.line.event.kind().name(),
    data,
    attempt: line.attempt,
    lost: line.lost,
    source: match line.source {
      Source::Artifact(key) => key.to_hex(),
      Source::Journal => "journal".to_owned(),
    },
  })
}

/// One event of a run's log: its sequence number, time, units and kind, and the line as the journal holds it.
///
/// Example:
///     >>> event = next(iter(run.events()))
///     >>> event.kind, event.seq
///     ('open', 0)
#[pyclass(name = "Event", module = "thought_embeddings.runs", frozen)]
pub(crate) struct PyEvent {
  /// The event.
  inner: Arc<Read>,
}

#[pymethods]
impl PyEvent {
  /// The sequence number: dense from 0 per run, across attempts and segments.
  #[getter]
  fn seq(&self) -> u64 {
    self.inner.seq
  }

  /// When it was written, in Unix seconds.
  #[getter]
  fn t(&self) -> f64 {
    self.inner.t
  }

  /// The units done when it was written.
  #[getter]
  fn u(&self) -> u64 {
    self.inner.u
  }

  /// The kind, by its name in `EVENT_KINDS`.
  #[getter]
  fn kind(&self) -> &'static str {
    self.inner.kind
  }

  /// The attempt that wrote it; 0 when nothing says.
  #[getter]
  fn attempt(&self) -> u32 {
    self.inner.attempt
  }

  /// Whether a later attempt did its work again: drawn as a ghost, never as the curve.
  #[getter]
  fn lost(&self) -> bool {
    self.inner.lost
  }

  /// Where it was read: a segment's or the record's key, or `journal` for the live stretch.
  #[getter]
  fn source(&self) -> String {
    self.inner.source.clone()
  }

  /// The line as the journal holds it, `k`, `seq`, `t` and `u` included; a score's card is Verdict's JSON.
  #[getter]
  fn data<'py>(&self, py: Python<'py>) -> PyResult<Record<'py>> {
    Ok(Record(plain(py, &self.inner.data)?))
  }

  /// The event as Python would spell a summary of it.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> event
  ///     Event(seq=0, kind='open', u=0, attempt=1, lost=False)
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Event(seq={}, kind={}, u={}, attempt={}, lost={})",
      self.inner.seq,
      convert::repr(py, self.inner.kind)?,
      self.inner.u,
      self.inner.attempt,
      convert::repr(py, self.inner.lost)?
    ))
  }
}

/// Where an iterator takes its next event: a list read once, or a follower's queue.
enum Feed {
  /// The events, read once.
  Once(Mutex<VecDeque<Read>>),
  /// The follower's queue; an error ends it.
  Follow(Arc<Queue>),
}

/// The columns of `Events.table`.
struct Columns {
  /// Sequence numbers.
  seq: Vec<u64>,
  /// Unix seconds.
  t: Vec<f64>,
  /// Units done.
  u: Vec<u64>,
  /// Kinds, as indices into `EVENT_KINDS`.
  kind: Vec<u8>,
  /// Attempts.
  attempt: Vec<u32>,
  /// 1 where a later attempt did the work again.
  lost: Vec<u8>,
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

/// Follows `run` while it is written, putting each admitted event on `queue` once, in order; stops when the run is no
/// longer written (after its last lines), `cancel` fires, or a read fails, which ends the queue with the error.
///
/// A run this process's `job` trains is followed until the job ends: the follower waits for a run with no log yet, and
/// reads on into the job's attempt of a run that ended before it.
fn follow_run(store: &Store, run: &Key, filter: &EventFilter, job: Option<&Job>, queue: &Queue, cancel: &Cancel) {
  let taking = || job.is_some_and(|job| !job.has_ended());

  let mut reader = match RunFollower::open_taken(store, run, cancel, taking) {
    Ok(Some(reader)) => reader,
    Ok(None) => return queue.finish(Ok(())),
    Err(error) => return queue.finish(Err(error.to_string())),
  };

  loop {
    if cancel.is_cancelled() {
      return queue.finish(Ok(()));
    }

    let followed = match reader.wait_taken(WAIT, cancel, taking) {
      Ok(followed) => followed,
      Err(error) => return queue.finish(Err(error.to_string())),
    };

    let mut batch = Vec::with_capacity(followed.lines.len());

    for line in followed.lines.iter().filter(|line| filter.admits(line)) {
      match read(line) {
        Ok(read) => batch.push(read),
        Err(message) => {
          queue.push(batch, cancel);

          return queue.finish(Err(message));
        }
      }
    }

    if !queue.push(batch, cancel) {
      return queue.finish(Ok(()));
    }

    if followed.following != Following::Live {
      return queue.finish(Ok(()));
    }
  }
}

/// The columns of `reads`, in order.
fn columns<'a>(reads: impl ExactSizeIterator<Item = &'a Read>) -> Columns {
  let count = reads.len();
  let mut columns = Columns {
    seq: Vec::with_capacity(count),
    t: Vec::with_capacity(count),
    u: Vec::with_capacity(count),
    kind: Vec::with_capacity(count),
    attempt: Vec::with_capacity(count),
    lost: Vec::with_capacity(count),
  };

  for read in reads {
    let code = EVENT_KINDS.iter().position(|kind| *kind == read.kind).unwrap_or(0);

    columns.seq.push(read.seq);
    columns.t.push(read.t);
    columns.u.push(read.u);
    columns.kind.push(u8::try_from(code).unwrap_or(u8::MAX));
    columns.attempt.push(read.attempt);
    columns.lost.push(u8::from(read.lost));
  }

  columns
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
