//! [`PyRun`]: one run, read afresh from the store each time it is asked, steered by requests, and waited on.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use the::runs::control::Request;
use the::runs::event::EventKind;
use the::runs::export::Format;
use the::runs::list::State;
use the::store::{Key, Store};
use the::train::Recipe;

use super::events::{EventFilter, PyEvents};
use super::job::Job;
use super::log::{self, PyRunLog, scalar};
use super::series::PySeries;
use super::{refuse, to_py_runs};
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::choice::Choice;
use crate::convert::{self, plain};
use crate::task::{PyTask, start_thread};
use crate::train::{PyRecipe, short};
use crate::verdict::PyScorecard;
use crate::view::Typed;

mod access;
mod waiting;

pub(in crate::runs) use access::{card, moving};

use access::recorded;

/// What a handle knows of its run before the store does: its name and recipe.
#[derive(Clone)]
pub(crate) struct Known {
  /// The run's name.
  pub(crate) name: String,
  /// Its recipe.
  pub(crate) recipe: Recipe,
}

/// One run: its key, name, state and progress, its events and series, its scores, and requests to its trainer.
///
/// A run is read afresh from the store each time it is asked, so a live run's state, units and events move. A run
/// this process trains (`train.run(wait=False)`) can be waited on; Ctrl-C while waiting stops it, after it publishes
/// its state.
///
/// Example:
///     >>> run = runs.open(store, key)
///     >>> run.state, run.units
///     ('finished', (12, 12))
#[pyclass(name = "Run", module = "thought_embeddings.runs", frozen)]
pub(crate) struct PyRun {
  /// The store the run lives in.
  store: Store,
  /// The run's key.
  key: Key,
  /// What was known when the handle was made.
  known: Option<Known>,
  /// The job training it in this process, if any; replaced when `resume` starts a new attempt.
  job: Mutex<Option<Arc<Job>>>,
}

#[pymethods]
impl PyRun {
  /// The run's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.key.to_hex()
  }

  /// The run's name: `experiment/arm/dataset/protocol/held-out/seed`.
  #[getter]
  fn name(&self, py: Python<'_>) -> PyResult<String> {
    if let Some(known) = &self.known {
      return Ok(known.name.clone());
    }

    if let Some(started) = self.job().and_then(|job| job.started()) {
      return Ok(started.name);
    }

    Ok(
      self
        .summary(py)?
        .map_or_else(|| self.key.to_hex(), |summary| summary.name),
    )
  }

  /// The run's state now, by its name in `STATES`.
  #[getter]
  fn state(&self, py: Python<'_>) -> PyResult<Choice<State>> {
    Ok(Choice(self.current(py)?))
  }

  /// The units done and the units planned (None while unknown).
  #[getter]
  fn units(&self, py: Python<'_>) -> PyResult<(u64, Option<u64>)> {
    Ok(
      self
        .summary(py)?
        .map_or((0, None), |summary| (summary.done, summary.total)),
    )
  }

  /// The run's recipe, `exec` included, as it was started.
  #[getter]
  fn recipe(&self, py: Python<'_>) -> PyResult<PyRecipe> {
    if let Some(known) = &self.known {
      return Ok(PyRecipe::new(known.recipe.clone()));
    }

    if let Some(started) = self.job().and_then(|job| job.started()) {
      return Ok(PyRecipe::new(started.recipe));
    }

    recorded(&self.reader(py)?)?.map(PyRecipe::new).ok_or_else(|| {
      refuse(format!(
        "run {} has no `open` line yet: nothing says its recipe",
        self.key
      ))
    })
  }

  /// Asks the trainer to finish its update, publish a state and a segment, then park.
  ///
  /// Args:
  ///     timeout: Seconds to wait for the trainer to answer; the update in flight is finished first.
  ///
  /// Raises:
  ///     RunsError: No process holds the run, or it did not answer in time.
  #[pyo3(signature = (*, timeout = 30.0))]
  fn pause(&self, py: Python<'_>, timeout: f64) -> PyResult<()> {
    self.send(py, Request::Pause, timeout)
  }

  /// Continues the run: a parked one at once; a stopped or stale one as a new attempt, here, from its last state.
  ///
  /// A new attempt trains on a thread of this process, on the device its state records, and joins the run's chain;
  /// `wait` waits for it.
  ///
  /// Raises:
  ///     RunsError: The run is finished, or holds no state to start again from.
  ///     TrainError: The state's spec does not read.
  fn resume(&self, py: Python<'_>) -> PyResult<()> {
    self.resumed(py)
  }

  /// Asks the trainer to finish its update, publish a state and a segment, and leave.
  ///
  /// A run this process is still preparing is stopped before its first update, keeping nothing new.
  ///
  /// Args:
  ///     timeout: Seconds to wait for the trainer to answer; the update in flight is finished first.
  ///
  /// Raises:
  ///     RunsError: No process holds the run, or it did not answer in time.
  #[pyo3(signature = (*, timeout = 30.0))]
  fn stop(&self, py: Python<'_>, timeout: f64) -> PyResult<()> {
    match self.send(py, Request::Stop, timeout) {
      Ok(()) => Ok(()),
      Err(error) => match self.job().filter(|job| !job.has_ended()) {
        Some(job) => {
          job.stop();
          job.wait_ended(py, Duration::try_from_secs_f64(timeout).ok())?;

          Ok(())
        }
        None => Err(error),
      },
    }
  }

  /// Asks the trainer to publish a state and a segment now, and go on.
  ///
  /// Raises:
  ///     RunsError: No process holds the run, or it did not answer within 30 seconds.
  fn seal(&self, py: Python<'_>) -> PyResult<()> {
    self.send(py, Request::Seal, 30.0)
  }

  /// Waits until the run is no longer moving (finished, stopped, failed, stale), or `timeout` passes.
  ///
  /// The interpreter is free while waiting. For a run this process trains, Ctrl-C stops it: it finishes its update
  /// and publishes a state, then `KeyboardInterrupt` is raised. A run trained elsewhere is only watched.
  ///
  /// Args:
  ///     timeout: Seconds to wait at most; no limit when None.
  ///
  /// Returns:
  ///     The state it was in when the wait ended, by its name in `STATES`.
  ///
  /// Raises:
  ///     TrainError: The run this process trains failed.
  ///     KeyboardInterrupt: The wait was interrupted.
  ///
  /// Example:
  ///     >>> train.run(store, plan[0], wait=False).wait()
  ///     'finished'
  #[pyo3(signature = (timeout = None))]
  fn wait(&self, py: Python<'_>, timeout: Option<f64>) -> PyResult<String> {
    let limit = timeout
      .map(Duration::try_from_secs_f64)
      .transpose()
      .map_err(|_| PyValueError::new_err("timeout must be >= 0"))?;

    self.wait_for(py, limit)
  }

  /// Awaits the run as `wait()` waits for it: `await run` gives the state `wait()` returns, holding no thread.
  ///
  /// Cancelling the awaiting task (`asyncio.wait_for` on a timeout, say) stops only the wait, never the training: to
  /// stop the run, call `stop()`. Every awaited run trained in another process is watched by one thread.
  ///
  /// Returns:
  ///     The iterator of a future resolved with the state's name, as `wait()` returns it.
  ///
  /// Raises:
  ///     TrainError: The run this process trains failed.
  ///     RuntimeError: No event loop is running in this thread.
  fn __await__<'py>(&self, py: Python<'py>) -> PyResult<waiting::Awaited<'py>> {
    self.awaited(py).map(waiting::Awaited)
  }

  /// The run's events in sequence order, each saying where it was read and whether its work was done again.
  ///
  /// With `follow`, the iterator waits for new events while the run is live (or this process is still training it),
  /// on a bounded queue a reader thread fills; the interpreter is free while it waits, and Ctrl-C ends the wait.
  ///
  /// Args:
  ///     after: Only events with a larger sequence number.
  ///     kinds: Only these kinds of event, by their names in `EVENT_KINDS`.
  ///     follow: Whether to wait for new events while the run is live.
  ///     timeout: Seconds to wait for each next event at most; the iteration ends after it. No limit when None.
  ///
  /// Returns:
  ///     An iterator of events.
  ///
  /// Raises:
  ///     ValueError: A kind is not an event kind.
  ///
  /// Example:
  ///     >>> [event.kind for event in run.events(kinds=['open'])]
  ///     ['open']
  #[pyo3(signature = (
    *, after = -1,
    kinds = None,
    follow = false, timeout = None
  ))]
  fn events(
    &self,
    py: Python<'_>,
    after: i64,
    kinds: Option<Vec<Choice<EventKind>>>,
    follow: bool,
    timeout: Option<f64>,
  ) -> PyResult<PyEvents> {
    let filter = EventFilter::new(after, kinds);
    let limit = timeout
      .map(Duration::try_from_secs_f64)
      .transpose()
      .map_err(|_| PyValueError::new_err("timeout must be >= 0"))?;

    PyEvents::start(py, self.store.clone(), self.key, filter, follow, limit, self.job())
  }

  /// One training scalar over the run, such as `loss/total`: the redone (lost) points left out.
  ///
  /// Args:
  ///     name: The scalar's name.
  ///
  /// Returns:
  ///     Its points, as read-only arrays.
  ///
  /// Raises:
  ///     ValueError: The name is not a scalar a run writes.
  ///
  /// Example:
  ///     >>> run.series('loss/total').values.flags.writeable
  ///     False
  fn series(&self, py: Python<'_>, name: &str) -> PyResult<PySeries> {
    let name = scalar(name)?;

    Ok(PySeries::of(&self.reader(py)?, &name))
  }

  /// Several training scalars over the run, from one read of its log.
  ///
  /// Args:
  ///     names: The scalars' names.
  ///
  /// Returns:
  ///     Each name's series, as `series` gives it, by name.
  ///
  /// Raises:
  ///     ValueError: A name is not a scalar a run writes.
  #[pyo3(signature = (names: "typing.Sequence[str]"))]
  fn series_many(&self, py: Python<'_>, names: Vec<String>) -> PyResult<BTreeMap<String, PySeries>> {
    let reader = self.reader(py)?;

    py.detach(move || log::series_many(&reader, &names))
  }

  /// Reads the run's log once and holds it: every read of the `RunLog` after costs no store read.
  ///
  /// `Run`'s own methods each read the store afresh; read once with this when several reads of one moment will do.
  ///
  /// Args:
  ///     cancel: Stops the read when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The log.
  ///
  /// Raises:
  ///     RunsError: The run's log does not read.
  ///     StoreError: The store failed.
  ///     KeyboardInterrupt: The read was interrupted.
  ///
  /// Example:
  ///     >>> run.read().key == run.key
  ///     True
  #[pyo3(signature = (*, cancel = None))]
  fn read(&self, py: Python<'_>, cancel: Option<&Bound<'_, PyCancel>>) -> PyResult<PyRunLog> {
    let cancel = job_cancel(cancel.map(Bound::get));
    let (body, watch) = (self.reading(), cancel.clone());

    let reader = run_cancellable(py, "read-run", &cancel, std::convert::identity, move || body(&watch))?;

    Ok(PyRunLog::new(reader))
  }

  /// Starts `read` and returns its `Task` at once: the log is read on a Task thread.
  ///
  /// It takes `read`'s arguments and its result is `read`'s, from the running loop.
  ///
  /// Args:
  ///     cancel: Stops the read when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `RunLog`.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (*, cancel = None))]
  fn start_read(&self, py: Python<'_>, cancel: Option<&Bound<'_, PyCancel>>) -> PyResult<PyTask> {
    let body = self.reading();

    start_thread(py, "read-run", job_cancel(cancel.map(Bound::get)), move |cancel| {
      let reader = body(cancel)?;

      Ok(Box::new(move |py| Ok(Py::new(py, PyRunLog::new(reader))?.into_any())))
    })
  }

  /// The run's listing record now: one read of the listing, with the keys `runs.ls` gives each run.
  ///
  /// Returns:
  ///     The record, or None when the store knows nothing of the run.
  ///
  /// Raises:
  ///     RunsError: A file does not read.
  ///     StoreError: The store failed.
  ///
  /// Example:
  ///     >>> run.status()['state']
  ///     'finished'
  fn status<'py>(&self, py: Python<'py>) -> PyResult<Option<Typed<'py, super::SummaryHint>>> {
    self
      .summary(py)?
      .map(|summary| plain(py, &summary).map(Typed::new))
      .transpose()
  }

  /// The run's validation scorecards, each with the unit it was scored at.
  ///
  /// The held-out subject is never among them.
  ///
  /// Args:
  ///     label: Only cards of this label.
  ///
  /// Returns:
  ///     Each unit and its `verdict.Scorecard`, in sequence order, the redone ones left out.
  ///
  /// Raises:
  ///     RunsError: The run is unknown, or a card does not read.
  #[pyo3(signature = (*, label = None))]
  fn scorecards(&self, py: Python<'_>, label: Option<&str>) -> PyResult<Vec<(u64, PyScorecard)>> {
    log::scorecards(&self.reader(py)?, label)
  }

  /// The held-out report: one `verdict.Scorecard` per gallery, by label, each printing with its basis.
  ///
  /// Returns:
  ///     The cards by gallery label.
  ///
  /// Raises:
  ///     RunsError: The run has no held-out report yet.
  ///     VerdictError: The report does not read.
  ///     StoreError: The store failed.
  ///
  /// Example:
  ///     >>> 'basis' in str(next(iter(run.report().values())))
  ///     True
  fn report(&self, py: Python<'_>) -> PyResult<BTreeMap<String, PyScorecard>> {
    self.held_out(py)
  }

  /// Writes the run's events for other tools: long-form CSV, a TensorBoard event file, or JSON.
  ///
  /// Args:
  ///     path: The file to write; a name ending in `.zst` is written compressed.
  ///     format: `csv`, `tfevents` or `json`.
  ///
  /// Returns:
  ///     The file written.
  ///
  /// Raises:
  ///     ValueError: The format is not one of the three.
  ///     RunsError: The file cannot be written.
  #[pyo3(signature = (path, *, format = Choice(Format::Csv)))]
  fn export(&self, py: Python<'_>, path: PathBuf, format: Choice<Format>) -> PyResult<PathBuf> {
    let Choice(format) = format;
    let reader = self.reader(py)?;
    let (store, written) = (self.store.clone(), path.clone());

    py.detach(move || the::runs::export::to_file(&store, &reader, format, &written).map_err(to_py_runs))?;

    Ok(path)
  }

  /// The run as Python would spell a summary of it, its key shortened to 8 hex digits.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> run
  ///     Run(name='demo/base/demo/loso/S1/1', state='finished', key='...')
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    let key = self.key.to_hex();

    Ok(format!(
      "Run(name={}, state={}, key={})",
      convert::repr(py, self.name(py)?)?,
      convert::repr(py, self.state(py)?)?,
      convert::repr(py, short(&key))?
    ))
  }

  /// The run as HTML for a notebook: its state and progress, and its held-out score bars once evaluated.
  ///
  /// The bars are drawn by the dashboard's own score-bar component, with its refusals.
  ///
  /// Returns:
  ///     The HTML.
  #[pyo3(name = "_repr_html_")]
  fn repr_html(&self, py: Python<'_>) -> PyResult<String> {
    let name = self.name(py)?;
    let (store, key) = (self.store.clone(), self.key);

    py.detach(move || crate::dash::html::run(&store, &key, &name))
      .map_err(to_py_runs)
  }
}
