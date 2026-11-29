//! `thought_embeddings.obtain`: datasets (fetched, and built if asked) and models in one call, on one network budget.
//!
//! The record of each dataset is the one `ingest.fetch` and `ingest.build(dataset_index=True)` return, made by the same
//! builders; each model's is the one `models.fetch` returns.

use pyo3::prelude::*;
use the::hub::{HubError, ObtainOptions, ObtainSummary};
use the::store::Cancel;
use the::store::io::Lane;

use crate::aio::to_py_io;
use crate::cancel::{PyCancel, job_cancel};
use crate::ingest::{build_record, fetch_record, to_py_ingest};
use crate::models::{hub_options, to_py_model};
use crate::store::{PyStore, to_py};
use crate::task::{Deliver, PyTask, json, run_body, start_async};
use crate::view::{Typed, record_hint};

record_hint!(ObtainHint, "thought_embeddings", "ObtainRecord");

/// An obtain error as a Python exception: a dataset's keeps the engine's class, a model's the registry's.
fn to_py_obtain(error: HubError) -> PyErr {
  match error {
    HubError::Ingest(error) => to_py_ingest(error),
    other => to_py_model(other),
  }
}

/// What an obtain did, as the record its call returns: `datasets` (each `id`, `fetched` and `built`) and `models`.
///
/// # Errors
///
/// `StoreError` when a record does not serialise.
fn record(summary: &ObtainSummary) -> PyResult<Deliver> {
  let mut datasets = Vec::with_capacity(summary.datasets.len());

  for obtained in &summary.datasets {
    let built = match &obtained.built {
      Some(built) => build_record(built, true, false)?,
      None => serde_json::Value::Null,
    };

    datasets.push(serde_json::json!({
      "id": obtained.id,
      "fetched": fetch_record(&obtained.fetched),
      "built": built,
    }));
  }

  let models = serde_json::to_value(&summary.models).map_err(to_py)?;

  Ok(json(serde_json::json!({ "datasets": datasets, "models": models })))
}

/// The options of one obtain: `build`, and the Hub's options with `token`.
fn options(build: bool, token: Option<String>) -> ObtainOptions {
  ObtainOptions {
    hub: hub_options(token),
    build,
  }
}

/// Fetches (and, with `build`, builds) some datasets and fetches some models, in one call on one network budget.
///
/// Every id and name is looked up before the first request, so an unknown one sends nothing. The datasets' legs and
/// the models' leg run side by side; an id or name given twice is obtained once. Ctrl-C stops the call with the
/// finished files kept.
///
/// Args:
///     store: The store everything becomes artifacts of.
///     datasets: The dataset ids, such as `'zuco1'`.
///     models: The model names, as the registry lists them.
///     build: Build each dataset as its files land.
///     token: A Hub access token for a gated model; `THE_HF_TOKEN` when None.
///     cancel: Stops the call when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     A record: `datasets`, one per id in order with its `id`, `fetched` (as `ingest.fetch` returns it) and `built`
///     (as `ingest.build(dataset_index=True)` returns it, or None without `build`), and `models`, one per name as
///     `models.fetch` returns it.
///
/// Raises:
///     IngestError: A dataset id has no adapter, or its fetch or build failed.
///     ModelError: A model is unknown, or its fetch failed.
///     StoreError: The store failed, or the call was stopped.
///     KeyboardInterrupt: The call was interrupted.
///
/// Example:
///     >>> _native.obtain(store, datasets=[], models=[])
///     {'datasets': [], 'models': []}
#[pyfunction]
#[pyo3(signature = (
  store, *,
  datasets: "typing.Sequence[str]",
  models: "typing.Sequence[str]",
  build = true, token = None, cancel = None
))]
pub(crate) fn obtain<'py>(
  py: Python<'py>,
  store: &PyStore,
  datasets: Vec<String>,
  models: Vec<String>,
  build: bool,
  token: Option<String>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Typed<'py, ObtainHint>> {
  let store = store.inner.clone();
  let options = options(build, token);

  let obtained = run_body(
    py,
    "obtain",
    &job_cancel(cancel.map(Bound::get)),
    move |cancel: &Cancel| {
      let summary = the::obtain(&store, &datasets, &models, &options, cancel).map_err(to_py_obtain)?;

      record(&summary)
    },
  )?;

  Ok(Typed::new(obtained.into_bound(py)))
}

/// Starts `obtain` and returns its `Task` at once: the legs run on the async runtime, holding no thread.
///
/// The ids and names are looked up on a file lane of the runtime, then every leg is awaited. It takes `obtain`'s
/// arguments and its result is `obtain`'s, from the running loop.
///
/// Args:
///     store: The store everything becomes artifacts of.
///     datasets: The dataset ids.
///     models: The model names.
///     build: Build each dataset as its files land.
///     token: A Hub access token for a gated model; `THE_HF_TOKEN` when None.
///     cancel: Stops the call when fired.
///
/// Returns:
///     The Task, whose result is the record `obtain` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (
  store, *,
  datasets: "typing.Sequence[str]",
  models: "typing.Sequence[str]",
  build = true, token = None, cancel = None
))]
pub(crate) fn start_obtain(
  py: Python<'_>,
  store: &PyStore,
  datasets: Vec<String>,
  models: Vec<String>,
  build: bool,
  token: Option<String>,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let store = store.inner.clone();
  let options = options(build, token);

  start_async(
    py,
    "obtain",
    job_cancel(cancel.map(Bound::get)),
    move |cancel| async move {
      let (plans, entries) = the::io::blocking(Lane::Call, &cancel, move |_| the::obtain_plan(&datasets, &models))
        .await
        .map_err(to_py_io)?
        .map_err(to_py_obtain)?;

      let summary = the::hub::obtain_async(store, plans, entries, options, cancel)
        .await
        .map_err(to_py_obtain)?;

      record(&summary)
    },
  )
}
