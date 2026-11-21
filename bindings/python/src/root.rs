//! The calls at the package's root: where each crate stands, the demo workspace, and the workspace's `.env` values.

use std::path::PathBuf;

use pyo3::prelude::*;
use the::CRATES;
use the::store::Cancel;
use the::testing::DemoError;

use crate::cancel::{PyCancel, job_cancel};
use crate::task::{Deliver, PyTask, json, run_body, start_thread};
use crate::{anchor_workspace, ir, models, store};

/// Where one crate stands against the implementation plan.
///
/// Example:
///     >>> status = {crate.name: crate for crate in thought_embeddings.crates()}
///     >>> status['the-store'].built
///     True
#[pyclass(module = "thought_embeddings", frozen, get_all)]
pub(crate) struct CrateStatus {
  /// The crate's name, for example `the-store`.
  name: &'static str,
  /// The implementation phase that builds it.
  phase: u8,
  /// Whether that phase's gate has passed.
  built: bool,
  /// One line on what the crate does.
  summary: &'static str,
}

#[pymethods]
impl CrateStatus {
  /// The status as Python would spell its constructor call: name, phase and whether it is built.
  ///
  /// Returns:
  ///     The text, with Python's quoting and `True`/`False`.
  ///
  /// Example:
  ///     >>> thought_embeddings.crates()[0]
  ///     CrateStatus(name='the-store', phase=0, built=True)
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "CrateStatus(name={}, phase={}, built={})",
      crate::convert::repr(py, self.name)?,
      self.phase,
      crate::convert::repr(py, self.built)?,
    ))
  }
}

/// Lists where every crate stands against the implementation plan.
///
/// Returns:
///     One `CrateStatus` per library crate, in phase order.
///
/// Example:
///     >>> [crate.name for crate in thought_embeddings.crates()][:2]
///     ['the-store', 'the-ir']
#[pyfunction]
pub(crate) fn crates() -> Vec<CrateStatus> {
  CRATES
    .iter()
    .map(|status| CrateStatus {
      name: status.name,
      phase: status.phase,
      built: status.built,
      summary: status.summary,
    })
    .collect()
}

/// Reads the workspace's `.env` file without changing the environment; the package applies it at import.
///
/// The file sits at the root of the thought-embeddings workspace the package was built from (or the one enclosing the
/// current directory). A non-empty `THE_NO_DOTENV` turns it off.
///
/// Returns:
///     Each `THE_*` `(name, value)` pair in file order; empty when there is no file or it is turned off.
///
/// Raises:
///     OSError: If the file exists but cannot be read, or a line is not `NAME=value`.
///
/// Example:
///     >>> from thought_embeddings import _native
///     >>> all(isinstance(name, str) for name, _ in _native._dotenv_values())
///     True
#[pyfunction(name = "_dotenv_values")]
pub(crate) fn dotenv_values() -> PyResult<Vec<(String, String)>> {
  anchor_workspace();

  the::dotenv::values().map_err(|error| pyo3::exceptions::PyOSError::new_err(error.to_string()))
}

/// Maps a demo workspace error to its Python exception: the layers below keep their own classes.
fn to_py_demo(error: DemoError) -> PyErr {
  match error {
    DemoError::Store(error) => store::to_py(error),
    DemoError::Ir(error) => ir::to_py_ir(error),
    DemoError::Hub(error) => models::to_py_model(error),
    DemoError::Io { path, source } => pyo3::exceptions::PyOSError::new_err(format!("{}: {source}", path.display())),
  }
}

/// Writes a small workspace of synthetic data in which a plan, a run and text targets work, with no download.
///
/// The folder gets a catalogue with the experiments `demo` and `demo-trials`, a registry with the tiny text encoder
/// `tiny-bert`, and a store holding the datasets `demo` and `demo-trials` and the model's files. The catalogue and the
/// registry are found from the working directory, so work inside it (`contextlib.chdir`) and pass its store.
///
/// Args:
///     root: The folder to make the workspace in; created if needed.
///     cancel: The flag the call runs under; the writer is short and takes no token, so it runs to its end.
///
/// Returns:
///     A record: `root`, `store`, the `model`, the `experiment`, its `dataset` and the `trials` experiment and dataset.
///
/// Raises:
///     OSError: A file or folder could not be written.
///     StoreError: The store failed.
///     IrError: A synthetic dataset could not be built.
///     ModelError: The registry or the model's files were refused.
///     KeyboardInterrupt: The work was interrupted.
///
/// Example:
///     >>> _native.demo_workspace(tempfile.mkdtemp())['model']
///     'tiny-bert'
#[pyfunction]
#[pyo3(signature = (root, *, cancel = None) -> "dict[str, str]")]
pub(crate) fn demo_workspace(
  py: Python<'_>,
  root: PathBuf,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Py<PyAny>> {
  run_body(py, "demo-workspace", &job_cancel(cancel.map(Bound::get)), demo(root))
}

/// Starts `demo_workspace` and returns its `Task` at once: the workspace is written on a Task thread.
///
/// It takes `demo_workspace`'s arguments and its result is `demo_workspace`'s, from the running loop.
///
/// Args:
///     root: The folder to make the workspace in; created if needed.
///     cancel: The flag the call runs under; fired before the Task starts, the writer never runs.
///
/// Returns:
///     The Task, whose result is the record `demo_workspace` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (root, *, cancel = None))]
pub(crate) fn start_demo_workspace(
  py: Python<'_>,
  root: PathBuf,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  start_thread(py, "demo-workspace", job_cancel(cancel.map(Bound::get)), demo(root))
}

/// The body of `demo_workspace` and `start_demo_workspace`: the demo writer, then its record.
fn demo(root: PathBuf) -> impl FnOnce(&Cancel) -> PyResult<Deliver> + Send + 'static {
  move |_: &Cancel| -> PyResult<Deliver> {
    let made = the::testing::demo_workspace(&root).map_err(to_py_demo)?;

    Ok(json(serde_json::json!({
      "root": made.root,
      "store": made.store,
      "model": made.model,
      "experiment": made.experiment,
      "dataset": made.dataset,
      "trials": made.trials,
    })))
  }
}
