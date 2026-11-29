//! `models.parity`: a BERT-family encoder run against reference outputs, with the record it publishes.

use std::path::PathBuf;

use pyo3::prelude::*;
use the::hub::Registry;
use the::store::{Cancel, Store};
use the::text::TextError;

use super::ParityHint;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::compute::process_settings;
use crate::store::PyStore;
use crate::task::{PyTask, start_thread};
use crate::text::to_py_text;
use crate::view::Typed;

/// The record a parity gate gives, as the Python object its call returns.
fn record_of(stored: &the::text::StoredParity) -> serde_json::Value {
  serde_json::json!({
    "key": stored.artifact.key().to_hex(),
    "outcome": stored.outcome,
    "passed": stored.report.passed(),
    "report": stored.report,
  })
}

/// The body of `parity` and `start_parity`: the gate run under the call's token.
fn gating(
  store: Store,
  name: String,
  reference: PathBuf,
) -> impl FnOnce(&Cancel) -> Result<serde_json::Value, TextError> + Send + 'static {
  move |cancel: &Cancel| {
    let registry = Registry::find()?;
    let entry = registry.get(&name)?;
    let settings = process_settings(Some(&store))?;
    let compute = the::compute::Compute::resolve(Some(the::compute::DeviceSpec::FLEX), &settings)?;

    the::text::parity(&store, entry, &reference, &compute, cancel).map(|stored| record_of(&stored))
  }
}

/// Runs a BERT-family encoder against reference outputs and publishes the record, or finds it.
///
/// The gate checks every stored file, the token ids and the hidden states and pooled vectors in `f64` and `f32` against
/// the reference. A gate that fails is recorded too: `failures` says why.
///
/// Args:
///     store: The store the model's files and the record live in.
///     name: The model's name.
///     reference: The reference file (`.npz`) made by the reference implementation.
///     cancel: Stops the gate when fired; Ctrl-C fires only the call's own child of it.
///
/// Returns:
///     A record: the gate's `report` with every difference it measured, `passed`, the record's `key` and `outcome`.
///
/// Raises:
///     TextError: A file is not in the store, the reference is malformed or names another revision, or the entry is not
///         a BERT-family encoder.
///     KeyboardInterrupt: The gate was interrupted.
///
/// Example:
///     >>> _native.models.parity(store, 'tiny-bert', 'reference.npz')['passed']
///     True
#[pyfunction]
#[pyo3(signature = (store, name, reference, *, cancel = None))]
pub(crate) fn parity<'py>(
  py: Python<'py>,
  store: &PyStore,
  name: &str,
  reference: PathBuf,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<Typed<'py, ParityHint>> {
  let cancel = job_cancel(cancel.map(Bound::get));
  let (body, watch) = (gating(store.inner.clone(), name.to_owned(), reference), cancel.clone());

  let record = run_cancellable(py, "parity", &cancel, to_py_text, move || body(&watch))?;

  Ok(Typed::new(crate::convert::to_python(py, &record)?))
}

/// Starts `parity` and returns its `Task` at once: the gate runs on a Task thread.
///
/// It takes `parity`'s arguments and its result is `parity`'s, from the running loop.
///
/// Args:
///     store: The store the model's files and the record live in.
///     name: The model's name.
///     reference: The reference file (`.npz`) made by the reference implementation.
///     cancel: Stops the gate when fired.
///
/// Returns:
///     The Task, whose result is the record `parity` returns.
///
/// Raises:
///     RuntimeError: No event loop is running in this thread.
#[pyfunction]
#[pyo3(signature = (store, name, reference, *, cancel = None))]
pub(crate) fn start_parity(
  py: Python<'_>,
  store: &PyStore,
  name: &str,
  reference: PathBuf,
  cancel: Option<&Bound<'_, PyCancel>>,
) -> PyResult<PyTask> {
  let body = gating(store.inner.clone(), name.to_owned(), reference);

  start_thread(py, "parity", job_cancel(cancel.map(Bound::get)), move |cancel| {
    Ok(crate::task::json(body(cancel).map_err(to_py_text)?))
  })
}
