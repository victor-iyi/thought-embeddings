//! [`PyEvents`], a run's events as an iterator, and [`PyEvent`], one of them.
//!
//! Without `follow` the events are read once. With it, a reader thread follows the run with one [`RunFollower`], which
//! reads only what was written since its last read, and puts each new event on a queue of [`QUEUE`] events; the
//! iterator waits on the queue with the interpreter released, checking for Ctrl-C every [`POLL`]. The thread stops
//! when the run stops being written, when the iterator is dropped (which fires the thread's [`Cancel`]), or when a read
//! fails, which the iterator then raises.

use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use serde_json::Value;
use the::runs::RunFollower;
use the::runs::reader::{FOLLOW_EVERY, Following, ReadLine, Source};
use the::store::{Cancel, Key, Store};

use super::job::Job;
use super::to_py_runs;
use crate::cancel::POLL;
use crate::convert::{self, plain};
use crate::view::Record;

// The follower returns as soon as something is new, so this only bounds how long one wait lasts.
/// The longest one wait of a follower for new lines.
const WAIT: Duration = Duration::from_secs(60);

// The follower's own wait looks at its cancel this often; the wait for a run to start does the same.
/// How often a wait for a run's first line looks at its cancel.
const CANCEL_EVERY: Duration = Duration::from_millis(10);

// Large enough that a reader rarely waits on a slow consumer, small enough that a stalled one holds little.
/// The most events waiting on a follower's queue; the reader blocks when it is full.
const QUEUE: usize = 1024;

/// The kinds of event a run writes, in the schema's order.
pub(crate) const EVENT_KINDS: [&str; the::runs::event::KINDS.len()] = the::runs::event::KINDS;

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
        .is_none_or(|kinds| kinds.iter().any(|kind| kind == line.line.event.kind()))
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
    kind: line.line.event.kind(),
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
  Once(VecDeque<Read>),
  /// The follower's queue; an error ends it.
  Follow(Receiver<Result<Read, String>>),
}

/// A run's events, in sequence order; with `follow`, new ones as they are written.
///
/// Example:
///     >>> events = run.events(kinds=['scalars'])
///     >>> all(event.kind == 'scalars' for event in events)
///     True
#[pyclass(name = "Events", module = "thought_embeddings.runs", frozen)]
pub(crate) struct PyEvents {
  /// Where the next event comes from.
  feed: Mutex<Feed>,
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
    let stop = Cancel::new();

    let feed = if follow {
      let (outbox, inbox) = sync_channel(QUEUE);
      let watch = stop.clone();

      std::thread::Builder::new()
        .name("the-events".to_owned())
        .spawn(move || {
          follow_run(&store, &run, &filter, job.as_deref(), &outbox, &watch);

          tracing::debug!(target: "the_py::events", run = %run.to_hex(), "stopped following the run");
        })
        .map_err(|error| PyRuntimeError::new_err(format!("cannot start the events thread: {error}")))?;

      Feed::Follow(inbox)
    } else {
      let found = py.detach(move || -> PyResult<VecDeque<Read>> {
        let reader = the::runs::open(&store, &run.to_hex()).map_err(to_py_runs)?;

        reader
          .lines()
          .iter()
          .filter(|line| filter.admits(line))
          .map(read)
          .collect::<Result<_, _>>()
          .map_err(super::refuse)
      })?;

      Feed::Once(found)
    };

    Ok(Self {
      feed: Mutex::new(feed),
      timeout,
      stop,
    })
  }
}

/// Sleeps for `span`, or less if `cancel` fires; returns whether it fired.
fn pause(span: Duration, cancel: &Cancel) -> bool {
  let until = Instant::now() + span;

  while Instant::now() < until {
    if cancel.is_cancelled() {
      return true;
    }

    std::thread::sleep(CANCEL_EVERY.min(until.saturating_duration_since(Instant::now())));
  }

  cancel.is_cancelled()
}

/// Opens a follower of `run`, waiting while this process's `job` prepares a run that has no log yet.
///
/// Returns `None` once `cancel` fires, or after sending the error that ends the following.
fn open_follower(
  store: &Store,
  run: &Key,
  job: Option<&Job>,
  outbox: &SyncSender<Result<Read, String>>,
  cancel: &Cancel,
) -> Option<RunFollower> {
  loop {
    if cancel.is_cancelled() {
      return None;
    }

    match RunFollower::open(store, run) {
      Ok(follower) => return Some(follower),
      Err(_) if job.is_some_and(|job| !job.has_ended()) => {
        if pause(FOLLOW_EVERY, cancel) {
          return None;
        }
      }
      Err(error) => {
        let _ = outbox.send(Err(error.to_string()));

        return None;
      }
    }
  }
}

/// Follows `run` while it is written, sending each admitted event once, in order; stops when the run is no longer
/// written (after its last lines), the receiver is gone, `cancel` fires, or a read fails.
///
/// A run this process's `job` trains is followed until the job ends: a run that ended before the job's attempt took it
/// (a resumed run) is opened again, past the events already sent.
fn follow_run(
  store: &Store,
  run: &Key,
  filter: &EventFilter,
  job: Option<&Job>,
  outbox: &SyncSender<Result<Read, String>>,
  cancel: &Cancel,
) {
  let mut next = 0;

  'open: loop {
    let Some(mut reader) = open_follower(store, run, job, outbox, cancel) else {
      return;
    };

    loop {
      if cancel.is_cancelled() {
        return;
      }

      let followed = match reader.wait(WAIT, cancel) {
        Ok(followed) => followed,
        Err(error) => {
          let _ = outbox.send(Err(error.to_string()));

          return;
        }
      };

      // A follower opened again returns the run from its first line: skip what was sent before.
      let fresh = followed.lines.partition_point(|line| line.line.seq < next);

      for line in &followed.lines[fresh..] {
        next = line.line.seq + 1;

        if filter.admits(line) && outbox.send(read(line)).is_err() {
          return;
        }
      }

      if followed.following == Following::Live {
        continue;
      }

      if job.is_some_and(|job| !job.has_ended()) && !pause(FOLLOW_EVERY, cancel) {
        continue 'open;
      }

      return;
    }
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
    let started = Instant::now();

    loop {
      let next = py.detach(|| {
        let mut feed = self.feed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);

        match &mut *feed {
          Feed::Once(found) => Ok(found.pop_front().map(Ok)),
          Feed::Follow(inbox) => match inbox.recv_timeout(POLL) {
            Ok(read) => Ok(Some(read)),
            Err(RecvTimeoutError::Disconnected) => Ok(None),
            Err(RecvTimeoutError::Timeout) => Err(()),
          },
        }
      });

      match next {
        Ok(Some(Ok(read))) => {
          return Ok(Some(PyEvent { inner: Arc::new(read) }));
        }
        Ok(Some(Err(message))) => return Err(super::refuse(message)),
        Ok(None) => return Ok(None),
        Err(()) => {
          if self.timeout.is_some_and(|timeout| started.elapsed() >= timeout) {
            return Ok(None);
          }

          py.check_signals()?;
        }
      }
    }
  }
}
