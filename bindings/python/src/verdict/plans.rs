//! `verdict.plan_summaries`: a plan's summary for several gallery labels, each report read once.

use pyo3::exceptions::PyTypeError;
use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

use the::store::{Cancel, Store};
use the::train::Plan;

use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::runs::{Grouped, PySummary, grouped, to_py_runs};
use crate::store::PyStore;
use crate::task::{PyTask, start_thread};
use crate::view::{Typed, dict_hint};

// Named by its module: the class is `Summary` in `thought_embeddings.runs`, as verdict has a `Summary` of its own.
dict_hint!(
  RunSummariesHint,
  PyStaticExpr::Attribute {
    value: &PyStaticExpr::Name {
      id: "thought_embeddings.runs"
    },
    attr: "Summary",
  }
);

/// Each label of `labels` once, in the order given.
///
/// # Errors
///
/// `TypeError` unless `labels` is an iterable of strings (a lone string is refused: it would read as its letters).
fn distinct_labels(labels: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
  let wrong = || PyTypeError::new_err("labels must be an iterable of label names, not a single string");

  if labels.is_instance_of::<PyString>() {
    return Err(wrong());
  }

  let mut seen = std::collections::HashSet::new();
  let mut distinct = Vec::new();

  for label in labels.try_iter().map_err(|_| wrong())? {
    let label = label?.extract::<String>().map_err(|_| wrong())?;

    if seen.insert(label.clone()) {
      distinct.push(label);
    }
  }

  Ok(distinct)
}

/// The body of `plan_summaries` and `start_plan_summaries`: the plan resolved, then the library's summary per label.
fn summarizing(
  store: Store,
  plan: String,
  labels: Vec<String>,
) -> impl FnOnce(&Cancel) -> PyResult<Vec<(String, Grouped)>> + Send + 'static {
  move |cancel: &Cancel| {
    let key = the::runs::list::plan_key(&store, &plan).map_err(to_py_runs)?;
    let plan = Plan::read(&store, &key).map_err(crate::train::to_py_train_error)?;
    let summaries = the::train::summaries(&store, &plan, &labels, cancel).map_err(crate::train::to_py_train_error)?;

    labels
      .into_iter()
      .zip(summaries)
      .map(|(label, summary)| Ok((label, grouped(summary)?)))
      .collect()
  }
}

/// Verdict's held-out summary of a plan for several gallery labels, reading each cell's report once.
///
/// Each label's summary is what `runs.summary(store, plan, label=label)` gives: one `verdict.Loso` per scored
/// `(arm, seed)`, and the cells without a card named in `unscored`. Asking for `n` labels one call at a time reads
/// every report `n` times; this reads each once.
///
/// Args:
///     store: The store.
///     plan: The plan: its pin's name (with or without `plan.`), its key, or a unique prefix of its key.
///     labels: The galleries, by the label their cards carry; a label that repeats is summarised once.
///     cancel: Stops the call when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     Each label, in the order given, and its `runs.Summary`.
///
/// Raises:
///     RunsError: The plan is unknown or ambiguous.
///     VerdictError: The cards cannot be summarised.
///     StoreError: The store failed, or the call was stopped.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> summaries = verdict.plan_summaries(store, plan.key, labels=['text', 'cross_reader'])
///     >>> list(summaries)
///     ['text', 'cross_reader']
#[pyfunction]
#[pyo3(signature = (store, plan, *, labels: "typing.Iterable[str]", cancel = None))]
pub(crate) fn plan_summaries<'py>(
  py: Python<'py>,
  store: &PyStore,
  plan: &str,
  labels: &Bound<'_, PyAny>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Typed<'py, RunSummariesHint>> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (
    summarizing(store.inner.clone(), plan.to_owned(), distinct_labels(labels)?),
    cancel.clone(),
  );

  let summaries = run_cancellable(py, "plan-summaries", &cancel, std::convert::identity, move || {
    body(&watch)
  })?;

  let out = PyDict::new(py);

  for (label, (groups, unscored)) in summaries {
    out.set_item(label, PySummary::new(groups.into_iter().collect(), unscored))?;
  }

  Ok(Typed::new(out.into_any()))
}

/// Starts `plan_summaries` and returns its `Task` at once: the reports are read on a Task thread.
///
/// It takes `plan_summaries`'s arguments and its result is `plan_summaries`'s, from the running loop.
///
/// Args:
///     store: The store.
///     plan: The plan, as `plan_summaries` takes it.
///     labels: The galleries, by the label their cards carry.
///     cancel: Stops the call when fired.
///
/// Returns:
///     The Task, whose result is the dict `plan_summaries` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, plan, *, labels, cancel = None))]
pub(crate) fn start_plan_summaries(
  py: Python<'_>,
  store: &PyStore,
  plan: &str,
  labels: &Bound<'_, PyAny>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = summarizing(store.inner.clone(), plan.to_owned(), distinct_labels(labels)?);

  start_thread(
    py,
    "plan-summaries",
    job_cancel(cancel.map(Bound::get)),
    move |cancel| {
      let summaries = body(cancel)?;

      Ok(Box::new(move |py| {
        let out = PyDict::new(py);

        for (label, (groups, unscored)) in summaries {
          out.set_item(label, PySummary::new(groups.into_iter().collect(), unscored))?;
        }

        Ok(out.into_any().unbind())
      }))
    },
  )
}
