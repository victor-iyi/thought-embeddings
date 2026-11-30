//! `thought_embeddings.runs`: the runs a store knows, listed, opened, read, steered, exported and checked.
//!
//! Every call is a thin layer over [`the::runs`]. A listing reads pins, live folders and one small JSON per run; it
//! walks no chain. A [`PyRun`] reads the store each time it is asked, so it shows a live run as it moves.

mod digest;
mod events;
pub(crate) mod job;
mod log;
mod run;
mod series;
pub(crate) mod signal;
mod watch;

use std::sync::Arc;

use pyo3::prelude::*;
use the::runs::RunsError as Error;
use the::runs::list::{RunSummary, State};
use the::store::{Cancel, Store};
use the::train::Plan;
use the::verdict::PlanSummary;

pub(crate) use digest::PySummary;
pub(crate) use events::{PyEvent, PyEvents};
pub(crate) use log::PyRunLog;
pub(crate) use run::{Known, PyRun};
pub(crate) use series::PySeries;

use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::choice::{Choice, Names};
use crate::convert::plain;
use crate::error::native_error;
use crate::store::{PyStore, to_py};
use crate::task::{PyTask, start_thread};
use crate::verdict::PyLoso;
use crate::view::{Typed, record_hint};

record_hint!(
  SummaryHint,
  SummariesHint,
  "thought_embeddings.runs",
  "RunSummaryRecord"
);
record_hint!(LineageHint, "thought_embeddings.runs", "LineageRecord");

native_error! {
  /// An error raised by the runs layer.
  ///
  /// Raised for a run or plan that is unknown or ambiguous, a request to a run no process holds, a trainer that did
  /// not answer in time, a run with no held-out report yet, and a log that does not read.
  ///
  /// Store failures raise `StoreError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     runs.open(store, 'nothing-here')
  ///     ... except thought_embeddings.runs.RunsError as error:
  ///     ...     print('nothing-here' in str(error))
  ///     True
  RunsError in "thought_embeddings.runs";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(RunsError('not live'))
  ///     'not live'
  new;

  /// The runs layer's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// A message as a `RunsError`.
pub(crate) fn refuse(message: impl Into<String>) -> PyErr {
  PyErr::new::<RunsError, _>(message.into())
}

/// Maps a runs error to its Python exception: store failures keep their own class.
pub(crate) fn to_py_runs(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    other => refuse(crate::error::with_causes(&other)),
  }
}

/// A state's name, as the listing writes it.
pub(crate) fn state_name(state: State) -> String {
  state.name().to_owned()
}

/// Every run this store knows, newest first, as the listing reads them; only those of `plan` when one is named.
///
/// # Errors
///
/// The errors of reading the pins, the live folders and the plan.
fn summaries(store: &Store, plan: Option<&str>) -> Result<Vec<RunSummary>, Error> {
  match plan {
    None => the::runs::list(store),
    Some(plan) => {
      let key = the::runs::list::plan_key(store, plan)?;
      let rows = the::runs::plan::read(store, &key)?.runs;

      the::runs::list::plan(store, &rows)
    }
  }
}

/// Lists the runs this store knows, newest first, each with its state and progress; a plan's in plan order.
///
/// A listing reads pins, live folders and one small file per run; it walks no run's log. Score fields hold Verdict's
/// whole metric, never a bare number.
///
/// Args:
///     store: The store.
///     state: Only runs in this state, by its name in `STATES`.
///     experiment: Only runs of this experiment.
///     plan: Only the runs of this plan: a plan pin's name (with or without `plan.`), its key, or a unique prefix.
///
/// Returns:
///     One record per run: `key`, `id`, `name`, `state`, `scratch`, `experiment`, `arm`, `dataset`, `held_out`,
///     `seed`, `unit`, `done`, `total`, `rate`, `eta_s`, `started_unix_ms`, `updated_unix_ms`, `host`, `device`,
///     `attempt`, `epoch`, `selection`, `headline` and `report`.
///
/// Raises:
///     RunsError: The plan is unknown or ambiguous, or a file does not read.
///     StoreError: The store failed.
///
/// Example:
///     >>> [summary['state'] for summary in _native.runs.ls(store, plan=plan.key)][:1]
///     ['finished']
#[pyfunction]
#[pyo3(signature = (
  store, *,
  state = None, experiment = None, plan = None
))]
pub(crate) fn ls<'py>(
  py: Python<'py>,
  store: &PyStore,
  state: Option<Choice<State>>,
  experiment: Option<&str>,
  plan: Option<String>,
) -> PyResult<Typed<'py, SummariesHint>> {
  let state = state.map(|Choice(state)| state);
  let store = store.inner.clone();

  let mut found = py
    .detach(move || summaries(&store, plan.as_deref()))
    .map_err(to_py_runs)?;

  found.retain(|summary| {
    state.is_none_or(|state| summary.state == state)
      && experiment.is_none_or(|experiment| summary.experiment == experiment)
  });

  Ok(Typed::new(plain(py, &found)?))
}

/// The states a run can be in, as the listing names them.
pub(crate) const STATES: Names<State> = Names::ALL;

/// Opens one run: by key, unique prefix, name, `PLAN#index` or a `keep.<name>` pin.
///
/// The run is read afresh each time it is asked, so a live run's state and events move.
///
/// Args:
///     store: The store.
///     run: The run.
///
/// Returns:
///     The run.
///
/// Raises:
///     RunsError: No run answers to the name, or several do.
///     StoreError: The store failed.
///
/// Example:
///     >>> runs.open(store, run.key[:12]).key == run.key
///     True
#[pyfunction]
pub(crate) fn open(py: Python<'_>, store: &PyStore, run: &str) -> PyResult<PyRun> {
  let (store, id) = (store.inner.clone(), run.to_owned());
  let reading = store.clone();

  let key = py
    .detach(move || the::runs::list::resolve(&reading, &id))
    .map_err(to_py_runs)?;

  Ok(PyRun::new(store, key, None, None))
}

/// Checks a run's lineage and its held-out guard; moves nothing.
///
/// Args:
///     store: The store.
///     run: The run, as `open` takes it.
///
/// Returns:
///     A record: `run`, `epoch`, `links` (segments in the chain), `attempts`, `scores` (score events read),
///     `record` (or None), `breaks` (one line each), `losers` (ordinals of local copies that lost) and `clean`.
///
/// Raises:
///     RunsError: The run is unknown, or nothing says under which numerics epoch it was keyed.
///     StoreError: The store failed.
///
/// Example:
///     >>> _native.runs.verify(store, run.key)['clean']
///     True
#[pyfunction]
pub(crate) fn verify<'py>(py: Python<'py>, store: &PyStore, run: &str) -> PyResult<Typed<'py, LineageHint>> {
  let (store, id) = (store.inner.clone(), run.to_owned());

  let report = py.detach(move || the::runs::verify(&store, &id)).map_err(to_py_runs)?;

  let record = serde_json::json!({
    "run": report.run,
    "epoch": report.epoch,
    "links": report.links,
    "attempts": report.attempts,
    "scores": report.scores,
    "record": report.record,
    "breaks": report.breaks.iter().map(ToString::to_string).collect::<Vec<_>>(),
    "losers": report.losers.iter().map(|loser| loser.ordinal).collect::<Vec<_>>(),
    "clean": report.is_clean(),
  });

  Ok(Typed::new(plain(py, &record)?))
}

/// One (arm, seed) of a plan's summary: each scored fold's card and Verdict's summary of them.
pub(crate) type Group = ((String, u64), PyLoso);

/// The scored groups of a plan's summary, and a record for each cell the summary could not score.
pub(crate) type Grouped = (Vec<Group>, Vec<serde_json::Value>);

/// The groups of `plan`'s summary on the gallery `label`, each with the card of every fold it scored, and the cells
/// that have no card.
///
/// # Errors
///
/// The errors of reading the plan's cells and reports, and of Verdict's summary, as Python exceptions.
fn groups(store: &Store, plan: &Plan, label: &str, cancel: &Cancel) -> PyResult<Grouped> {
  let summary = the::train::summary(store, plan, label, cancel).map_err(crate::train::to_py_train_error)?;

  grouped(summary)
}

/// A plan's summary as its scored groups, each with the card of every fold it scored, and a record for each cell
/// that has no card.
///
/// # Errors
///
/// `StoreError` when a cell's reason does not serialise.
pub(crate) fn grouped(summary: PlanSummary) -> PyResult<Grouped> {
  let mut found = Vec::new();
  let mut unscored = Vec::new();

  for group in summary.groups {
    for cell in &group.missing {
      unscored.push(serde_json::json!({
        "arm": group.arm,
        "seed": group.seed,
        "held_out": cell.held_out,
        "reason": cell.reason,
        "kind": serde_json::to_value(&cell.why).map_err(to_py)?.get("kind").cloned(),
      }));
    }

    let Some(loso) = group.summary else {
      continue;
    };

    let folds = group
      .held_out
      .into_iter()
      .zip(group.cards.into_iter().map(Arc::new))
      .collect();

    found.push(((group.arm, group.seed), PyLoso { folds, summary: loso }));
  }

  Ok((found, unscored))
}

/// The body of `summary` and `start_summary`: the plan resolved and read, then its summary.
fn summarizing(
  store: Store,
  plan: String,
  label: String,
) -> impl FnOnce(&Cancel) -> PyResult<Grouped> + Send + 'static {
  move |cancel: &Cancel| {
    let key = the::runs::list::plan_key(&store, &plan).map_err(to_py_runs)?;
    let plan = Plan::read(&store, &key).map_err(crate::train::to_py_train_error)?;

    groups(&store, &plan, &label, cancel)
  }
}

/// Verdict's held-out leave-one-subject-out summary of a plan, one per arm and seed.
///
/// A plan holds catalogue runs only, so no scratch number enters a summary. An (arm, seed) none of whose runs has a
/// held-out card on the gallery has no `Loso`; every cell without a card is named, with its reason, in `unscored`.
///
/// Args:
///     store: The store.
///     plan: The plan: its pin's name (with or without `plan.`), its key, or a unique prefix of its key.
///     label: The gallery, by the label its cards carry.
///     cancel: Stops the summary when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     A read-only mapping from each scored `(arm, seed)` to its `verdict.Loso` (every fold's card and the summary over
///     them), whose `unscored` lists the cells left out and why.
///
/// Raises:
///     RunsError: The plan is unknown or ambiguous.
///     VerdictError: The cards cannot be summarised.
///     StoreError: The store failed.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> summary = runs.summary(store, plan.key, label='text')
///     >>> len(summary[('base', 1)]) > 0, summary.unscored
///     (True, [])
#[pyfunction]
#[pyo3(signature = (store, plan, *, label, cancel = None))]
pub(crate) fn summary(
  py: Python<'_>,
  store: &PyStore,
  plan: &str,
  label: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PySummary> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (
    summarizing(store.inner.clone(), plan.to_owned(), label.to_owned()),
    cancel.clone(),
  );

  let (groups, unscored) = run_cancellable(py, "runs-summary", &cancel, std::convert::identity, move || {
    body(&watch)
  })?;

  Ok(PySummary::new(groups.into_iter().collect(), unscored))
}

/// Starts `summary` and returns its `Task` at once: the summary runs on a Task thread.
///
/// It takes `summary`'s arguments and its result is `summary`'s, from the running loop.
///
/// Args:
///     store: The store.
///     plan: The plan, as `summary` takes it.
///     label: The gallery, by the label its cards carry.
///     cancel: Stops the summary when fired.
///
/// Returns:
///     The Task, whose result is the `Summary`.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, plan, *, label, cancel = None))]
pub(crate) fn start_summary(
  py: Python<'_>,
  store: &PyStore,
  plan: &str,
  label: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = summarizing(store.inner.clone(), plan.to_owned(), label.to_owned());

  start_thread(py, "runs-summary", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let (groups, unscored) = body(cancel)?;

    Ok(Box::new(move |py| {
      Ok(Py::new(py, PySummary::new(groups.into_iter().collect(), unscored))?.into_any())
    }))
  })
}
