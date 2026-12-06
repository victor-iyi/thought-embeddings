//! The `start_` forms of the engine calls: each runs its sync form's body as a `Task` and returns at once.

use std::path::PathBuf;

use pyo3::prelude::*;

use super::engine::{Asked, Building, Fetching, build_record, building, fetch_record, fetching, options, verifying};
use super::error::to_py_ingest;
use crate::cancel::{PyCancel, job_cancel};
use crate::store::PyStore;
use crate::task::{PyTask, json, start_async, start_thread};

/// Starts `fetch` and returns its `Task` at once: the downloads run on the async runtime, holding no thread.
///
/// It takes `fetch`'s arguments and its result is `fetch`'s, from the running loop. Fire `cancel` to stop it.
///
/// Args:
///     store: The store whose source-fingerprint cache records each download.
///     dataset: The dataset id, such as `'zuco1'`.
///     source: Where the files go, as `fetch` takes it.
///     downloads: Downloads at once (at most 6, which is the default); 0 counts as 1.
///     refresh: List the dataset's remote again even when the pinned source index covers every file.
///     cancel: Stops the fetch when fired.
///
/// Returns:
///     The Task, whose result is the record `fetch` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
///     IngestError: The dataset has no adapter.
#[pyfunction]
#[pyo3(signature = (
  store, dataset = "zuco1", source = None, downloads = None, *, refresh = false, cancel = None
))]
pub(crate) fn start_fetch(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  source: Option<PathBuf>,
  downloads: Option<usize>,
  refresh: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let Fetching { store, adapter, root } = fetching(store.get(), dataset, source)?;

  start_async(
    py,
    "fetch",
    job_cancel(cancel.map(Bound::get)),
    move |cancel| async move {
      let options = options(None, downloads, refresh, &cancel);
      let summary = the::ingest::fetch_async(store, adapter, root, options)
        .await
        .map_err(to_py_ingest)?;

      Ok(json(fetch_record(&summary)))
    },
  )
}

/// Starts `verify` and returns its `Task` at once: the digests run on a Task thread.
///
/// It takes `verify`'s arguments and its result is `verify`'s, from the running loop. Fire `cancel` to stop it.
///
/// Args:
///     store: The store holding the built dataset.
///     dataset: The dataset id, such as `'zuco1'`.
///     references: The reference-digest folder, as `verify` takes it.
///     jobs: Units digested at once; 0 counts as 1.
///     allow_missing: Accept a folder without a reference for some units.
///     cancel: Stops the check when fired.
///
/// Returns:
///     The Task, whose result is the record `verify` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
///     IngestError: The dataset has no adapter, or no default reference folder can be named.
#[pyfunction]
#[pyo3(signature = (
  store,
  dataset = "zuco1",
  references = None,
  jobs = None,
  *,
  allow_missing = false,
  cancel = None,
))]
pub(crate) fn start_verify(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  references: Option<PathBuf>,
  jobs: Option<usize>,
  allow_missing: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = verifying(store.get(), dataset, references, jobs, allow_missing)?;

  start_thread(py, "verify", job_cancel(cancel.map(Bound::get)), body)
}

/// Starts `build` and returns its `Task` at once.
///
/// With `fetch`, the downloads run on the async runtime and each unit builds as its files land, holding no thread
/// while it waits; without, the build runs on a Task thread. It takes `build`'s arguments and its result is
/// `build`'s, from the running loop. Fire `cancel` to stop it.
///
/// Args:
///     store: The store to build into.
///     dataset: The dataset id, such as `'zuco1'`.
///     source: The dataset's folder, as `build` takes it.
///     jobs: Units run at once; 0 counts as 1.
///     fetch: Download whatever the source folder lacks first.
///     downloads: With `fetch`, downloads at once (at most 6, which is the default); 0 counts as 1.
///     refresh: With `fetch`, list the dataset's remote again even when the pinned source index covers every file.
///     dataset_index: Also return the dataset index this build pinned.
///     source_index: Also return the source index this build pinned.
///     cancel: Stops the build when fired.
///
/// Returns:
///     The Task, whose result is the record `build` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
///     IngestError: The dataset has no adapter, or no default source folder can be named.
#[expect(
  clippy::too_many_arguments,
  clippy::fn_params_excessive_bools,
  reason = "each is one argument of the Python call, besides the interpreter"
)]
#[pyfunction]
#[pyo3(signature = (
  store,
  dataset = "zuco1",
  source = None,
  jobs = None,
  fetch = false,
  *,
  downloads = None,
  refresh = false,
  dataset_index = false,
  source_index = false,
  cancel = None,
))]
pub(crate) fn start_build(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  source: Option<PathBuf>,
  jobs: Option<usize>,
  fetch: bool,
  downloads: Option<usize>,
  refresh: bool,
  dataset_index: bool,
  source_index: bool,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let building = building(store.get(), dataset, source, fetch)?;
  let asked = Asked {
    jobs,
    downloads,
    refresh,
    dataset_index,
    source_index,
  };
  let cancel = job_cancel(cancel.map(Bound::get));

  if !fetch {
    return start_thread(py, "build", cancel, move |cancel| building.blocking(&asked, cancel));
  }

  start_async(py, "build", cancel, move |cancel| async move {
    let options = options(asked.jobs, asked.downloads, asked.refresh, &cancel);
    let Building {
      store, adapter, source, ..
    } = building;

    let (_, summary) = the::ingest::fetch_and_build(store, adapter, source, options, None)
      .await
      .map_err(to_py_ingest)?;

    Ok(json(build_record(&summary, asked.dataset_index, asked.source_index)?))
  })
}
