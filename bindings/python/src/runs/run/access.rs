//! What a [`PyRun`] does for its Python methods: reads of the store, requests to the trainer, the wait on its job.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde_json::Value;
use the::runs::RunReader;
use the::runs::control::Request;
use the::runs::event::Event;
use the::runs::list::{RunSummary, State};
use the::store::{Key, Store};
use the::train::Recipe;
use the::verdict::Scorecard;

use super::{Known, PyRun};
use crate::runs::job::Job;
use crate::runs::{refuse, to_py_runs};
use crate::train::ORIGIN;
use crate::verdict::PyScorecard;

impl PyRun {
  /// A handle on `key` in `store`, with what is known of it and the job training it here.
  pub(crate) fn new(store: Store, key: Key, known: Option<Known>, job: Option<Arc<Job>>) -> Self {
    Self {
      store,
      key,
      known,
      job: Mutex::new(job),
    }
  }

  /// The job training the run in this process, if any.
  pub(super) fn job(&self) -> Option<Arc<Job>> {
    self
      .job
      .lock()
      .unwrap_or_else(std::sync::PoisonError::into_inner)
      .clone()
  }

  /// The listing's view of the run, read now with the interpreter released.
  ///
  /// # Errors
  ///
  /// The errors of reading the pins and the live folder.
  pub(super) fn summary(&self, py: Python<'_>) -> PyResult<Option<RunSummary>> {
    let (store, key) = (self.store.clone(), self.key);

    py.detach(move || the::runs::list::summary(&store, &key))
      .map_err(to_py_runs)
  }

  /// The run's state now: the listing's, else pending.
  ///
  /// # Errors
  ///
  /// As [`PyRun::summary`].
  pub(super) fn current(&self, py: Python<'_>) -> PyResult<State> {
    Ok(self.summary(py)?.map_or(State::Pending, |summary| summary.state))
  }

  /// The run's log, read once with the interpreter released.
  ///
  /// # Errors
  ///
  /// The errors of opening the run.
  pub(super) fn reader(&self, py: Python<'_>) -> PyResult<RunReader> {
    let (store, id) = (self.store.clone(), self.key.to_hex());

    py.detach(move || the::runs::open(&store, &id)).map_err(to_py_runs)
  }

  /// Sends `request` to the trainer and waits up to `timeout` seconds for its answer.
  ///
  /// # Errors
  ///
  /// `RunsError` when no process holds the run or it did not answer in time.
  pub(super) fn send(&self, py: Python<'_>, request: Request, timeout: f64) -> PyResult<()> {
    let wait = Duration::try_from_secs_f64(timeout).map_err(|_| PyValueError::new_err("timeout must be >= 0"))?;
    let (store, key) = (self.store.clone(), self.key);

    py.detach(move || the::runs::control::send(&store, &key, request, ORIGIN, wait))
      .map_err(to_py_runs)?;

    Ok(())
  }

  /// Waits for the job training the run here to end (Ctrl-C stops it first), raising its error.
  ///
  /// # Errors
  ///
  /// The job's error, or the interrupt.
  pub(crate) fn finish(&self, py: Python<'_>, timeout: Option<Duration>) -> PyResult<bool> {
    let Some(job) = self.job() else {
      return Ok(true);
    };

    if !job.wait_ended(py, timeout)? {
      return Ok(false);
    }

    match job.ended(py) {
      Some(Err(error)) => Err(error),
      _ => Ok(true),
    }
  }
}

/// Whether a run in `state` is still moving: a wait goes on.
pub(super) const fn moving(state: State) -> bool {
  matches!(
    state,
    State::Claimed | State::Preparing | State::Running | State::Paused | State::Finishing
  )
}

/// The recipe a run's `open` line records, its `exec` put back in.
///
/// # Errors
///
/// `TrainError` when the recorded recipe does not read.
pub(super) fn recorded(reader: &RunReader) -> PyResult<Option<Recipe>> {
  let Some(open) = reader.lines().iter().find_map(|line| match &line.line.event {
    Event::Open(open) => Some(open),
    _ => None,
  }) else {
    return Ok(None);
  };

  let mut recipe = open.recipe.clone();

  if let Value::Object(table) = &mut recipe
    && !table.contains_key("exec")
  {
    table.insert("exec".to_owned(), open.exec.clone());
  }

  Recipe::from_value(recipe)
    .map(Some)
    .map_err(|error| crate::train::refuse(error.to_string()))
}

/// A card as Verdict wrote it, read back into its scorecard.
///
/// # Errors
///
/// `RunsError` when the card does not read.
pub(super) fn card(text: &str) -> PyResult<PyScorecard> {
  let card: Scorecard = serde_json::from_str(text).map_err(|error| refuse(format!("a card does not read: {error}")))?;

  Ok(PyScorecard { inner: Arc::new(card) })
}
