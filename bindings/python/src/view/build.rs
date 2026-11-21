//! Running a view build on a worker thread under the call's token, starting it as a Task, and reading its arguments.

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pyclass::PyClass;
use pyo3::pyclass_init::PyClassInitializer;
use the::store::Cancel;
use the::view::{Epoch, Policy, Protocol, Signal, Split, View, ViewError as Error};

use super::{event_kind, parse, reference, to_py_view};
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::task::{PyTask, start_thread};

/// Runs one build of `view` on a worker thread, under a child of `cancel` that Ctrl-C fires, or under a token of its own.
///
/// A token stays fired, so each call gets a fresh one; the view it builds through shares everything `view` has opened.
///
/// # Errors
///
/// `KeyboardInterrupt` when Ctrl-C stopped the build, and the build's own error, as [`to_py_view`] maps it.
pub(super) fn build<T, F>(py: Python<'_>, view: &View, cancel: Option<&Bound<'_, PyCancel>>, job: F) -> PyResult<T>
where
  T: Send + 'static,
  F: FnOnce(&View) -> Result<T, Error> + Send + 'static,
{
  let cancel: Cancel = job_cancel(cancel.map(Bound::get));
  let view = view.cancelled_by(&cancel);

  run_cancellable(py, "view", &cancel, to_py_view, move || job(&view))
}

/// Starts one build of `view` as a Task on a Task thread; `wrap` makes the Python object of its result, on the loop.
///
/// # Errors
///
/// `RuntimeError` outside a running loop, or if the runtime cannot start.
pub(super) fn start<T, F, W>(
  py: Python<'_>,
  view: &Arc<View>,
  cancel: Option<&Bound<'_, PyCancel>>,
  job: F,
  wrap: W,
) -> PyResult<PyTask>
where
  T: Send + 'static,
  F: FnOnce(&View) -> Result<T, Error> + Send + 'static,
  W: FnOnce(Python<'_>, T) -> PyResult<Py<PyAny>> + Send + 'static,
{
  let view = Arc::clone(view);

  start_thread(py, "view", job_cancel(cancel.map(Bound::get)), move |cancel| {
    let made = job(&view.cancelled_by(cancel)).map_err(to_py_view)?;

    Ok(Box::new(move |py| wrap(py, made)))
  })
}

/// `value` as the Python object of its class.
///
/// # Errors
///
/// Whatever creating the object raises.
pub(super) fn object<C>(py: Python<'_>, value: C) -> PyResult<Py<PyAny>>
where
  C: PyClass + Into<PyClassInitializer<C>>,
{
  Ok(Py::new(py, value)?.into_any())
}

/// The epoch spec `View.epochs` takes its arguments as.
///
/// # Errors
///
/// `ValueError` for an unknown anchor, policy or containment.
pub(super) fn epoch_spec(
  anchor: &str,
  stream: &str,
  window: Option<(i64, i64)>,
  policy: &str,
  containment: &str,
) -> PyResult<Epoch> {
  let mut spec = Epoch::new(event_kind(anchor)?, stream)
    .policy(parse::<Policy>(
      "policy",
      policy,
      &["all", "first", "largest", "concat"],
    )?)
    .containment(parse("containment", containment, &["exclude", "keep"])?);

  if let Some((start_ns, end_ns)) = window {
    spec = spec.onset(start_ns, end_ns);
  }

  Ok(spec)
}

/// The split spec `View.splits` takes its arguments as.
///
/// # Errors
///
/// `ValueError` for an unknown protocol or unit.
pub(super) fn split_spec(protocol: &str, unit: &str, seed: u64, percent: u8) -> PyResult<Split> {
  let protocol = match protocol {
    "loso" => Protocol::Loso,
    "loso_stimulus" => Protocol::LosoStimulus { percent },
    "transfer_task" => Protocol::TransferTask,
    "enrollment" => Protocol::Enrollment { percent },
    other => {
      return Err(PyValueError::new_err(format!(
        "unknown protocol {other:?}; choose one of loso, loso_stimulus, transfer_task, enrollment"
      )));
    }
  };

  Ok(Split::new(protocol, event_kind(unit)?).seed(seed))
}

/// The signal `View.frame` takes its arguments as.
pub(super) fn signal_of(reference_name: &str, rate: Option<f64>) -> Signal {
  let signal = Signal::default().reference(reference(reference_name));

  match rate {
    Some(hz) => signal.rate(hz),
    None => signal,
  }
}
