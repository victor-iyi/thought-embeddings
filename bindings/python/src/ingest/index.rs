//! The source index as Python reads it, each unit with its native artifact's folder, and the gate on its parity.

use std::path::PathBuf;

use pyo3::prelude::*;
use the::ingest::{ParityState, SourceIndex, UnitRecord};
use the::store::{Cancel, Key, Store};

use super::adapter;
use super::error::{IngestError, to_py_ingest};
use crate::cancel::{PyCancel, job_cancel};
use crate::choice::Choice;
use crate::convert::to_python;
use crate::store::{PyStore, artifact_dirs, to_py};
use crate::task::{Deliver, PyTask, run_body, start_thread};
use crate::view::{Typed, record_hint};

record_hint!(SourceIndexHint, "thought_embeddings.ingest.source", "SourceIndexRecord");

/// The source index as plain data, with each unit's native artifact directory added as `root` (`None` without one)
/// and the index's own key as `key`.
///
/// The native artifacts are found and verified in the store, on every core unless the store has a remote tier (see
/// [`artifact_dirs`]). It needs no interpreter, so it runs on a worker thread.
///
/// `index` is the index read from, or just written to, the artifact `key`. Firing `cancel` stops the lookups early.
///
/// # Errors
///
/// - `IngestError` if a unit's native artifact is no longer in the store (or was quarantined on lookup).
/// - `StoreError` if the store cannot be read or the lookup was cancelled.
pub(super) fn source_record(
  store: &Store,
  key: Key,
  index: &SourceIndex,
  cancel: &Cancel,
) -> PyResult<serde_json::Value> {
  tracing::debug!(
    target: "the_py::ingest",
    dataset = %index.dataset,
    units = index.units.len(),
    "locating the units' native artifacts in the store"
  );

  // Only units with a native parse have an artifact to find; the others keep `None`.
  let natives: Vec<Key> = index.units.iter().filter_map(|unit| unit.native).collect();
  let mut dirs = artifact_dirs(store, &natives, cancel).map_err(to_py)?.into_iter();

  // `dirs` holds one answer per unit with a native artifact, in unit order.
  source_record_at(key, index, |_| dirs.next().flatten())
}

/// The source index as [`source_record`] gives it, from directories the caller already holds.
///
/// `native_dir` is asked only for a unit that has a native artifact, and answers where it is, or `None` if it is not
/// held. A build passes the directories it has just published to, so nothing is looked up in the store a second time.
///
/// # Errors
///
/// `IngestError` naming the first unit whose native artifact `native_dir` has no directory for.
pub(super) fn source_record_at(
  key: Key,
  index: &SourceIndex,
  mut native_dir: impl FnMut(&UnitRecord) -> Option<PathBuf>,
) -> PyResult<serde_json::Value> {
  let mut record = serde_json::to_value(index).map_err(to_py)?;
  record["key"] = key.to_hex().into();

  if let Some(units) = record["units"].as_array_mut() {
    for (entry, unit) in units.iter_mut().zip(&index.units) {
      let Some(native) = unit.native else {
        entry["root"] = serde_json::Value::Null;

        continue;
      };

      let Some(dir) = native_dir(unit) else {
        return Err(PyErr::new::<IngestError, _>(format!(
          "{}: its native artifact {native} is not in the store; build the dataset again",
          unit.name
        )));
      };

      entry["root"] = dir.to_string_lossy().into_owned().into();
    }
  }

  Ok(record)
}

/// Reads the pinned source index of a dataset without building anything.
///
/// Each unit's native artifact is located in the store, on every core. The lookup runs on a worker thread while
/// this call waits, so Ctrl-C stops it.
///
/// Args:
///     store: The store to read.
///     dataset: The dataset id, such as `'zuco1'`.
///     cancel: Stops the lookup when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     The source index: `key`, `dataset`, `native` (the native artifact kind), `verified` and `units`, each unit with
///     its native artifact directory as `root`; or `None` if the dataset was never built into this store.
///
/// Raises:
///     IngestError: Nothing is pinned under the id and no adapter implements it (a mistyped id), the index or one
///         of its native artifacts cannot be read, or the pinned index artifact is gone or failed verification.
///     StoreError: The store failed.
///     KeyboardInterrupt: The lookup was interrupted.
///
/// Example:
///     >>> source_index(store, 'zuco1') is None
///     True
#[pyfunction]
#[pyo3(signature = (store, dataset = "zuco1", *, cancel = None))]
pub(crate) fn source_index<'py>(
  py: Python<'py>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Option<Typed<'py, SourceIndexHint>>> {
  let body = looking_up(store.get(), dataset);
  let record = run_body(py, "source-index", &job_cancel(cancel.map(Bound::get)), body)?.into_bound(py);

  Ok((!record.is_none()).then(|| Typed::new(record)))
}

/// Starts `source_index` and returns its `Task` at once: the lookup runs on a Task thread.
///
/// It takes `source_index`'s arguments and its result is `source_index`'s, from the running loop.
///
/// Args:
///     store: The store to read.
///     dataset: The dataset id, such as `'zuco1'`.
///     cancel: Stops the lookup when fired.
///
/// Returns:
///     The Task, whose result is the index `source_index` returns, or None.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, dataset = "zuco1", *, cancel = None))]
pub(crate) fn start_source_index(
  py: Python<'_>,
  store: &Bound<'_, PyStore>,
  dataset: &str,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = looking_up(store.get(), dataset);

  start_thread(py, "source-index", job_cancel(cancel.map(Bound::get)), body)
}

/// The body of `source_index` and `start_source_index`: the pinned index with its units located, or None.
fn looking_up(store: &PyStore, dataset: &str) -> impl FnOnce(&Cancel) -> PyResult<Deliver> + Send + 'static {
  let store = store.inner.clone();
  let dataset = dataset.to_owned();

  move |cancel: &Cancel| -> PyResult<Deliver> {
    // A pin whose artifact is gone or failed verification is `LostIndex`, an `IngestError`, never "not built".
    let Some((key, index)) = the::ingest::pinned_source(&store, &dataset).map_err(to_py_ingest)? else {
      // Nothing is pinned under the id. A mistyped id is an error rather than reading as "never built"; a dataset
      // built by an adapter this build does not list is read above, by its pin alone.
      adapter(&dataset)?;

      return Ok(Box::new(|py| Ok(py.None())));
    };

    let record = source_record(&store, key, &index, cancel)?;

    Ok(Box::new(move |py| Ok(to_python(py, &record)?.unbind())))
  }
}

/// The source gate, shared with Rust: raises unless `verified` is set and every unit's parity state is `'pass'`.
///
/// Args:
///     verified: The index's `verified` flag.
///     files: Each unit's name and parity state (`'unchecked'`, `'pass'` or `'fail'`).
///
/// Raises:
///     IngestError: The index is unverified, naming how many units are unchecked and which failed.
///     ValueError: A state is not one of the three; the message lists them.
///
/// Example:
///     >>> require_verified(True, [('resultsZAB_NR.mat', 'pass')])
#[pyfunction]
#[pyo3(signature = (verified, files) -> "None")]
#[expect(clippy::needless_pass_by_value, reason = "PyO3 hands a list argument over owned")]
pub(crate) fn require_verified(verified: bool, files: Vec<(String, Choice<ParityState>)>) -> PyResult<()> {
  the::ingest::require_verified(
    verified,
    files.iter().map(|(name, Choice(state))| (name.as_str(), *state)),
  )
  .map_err(to_py_ingest)
}
