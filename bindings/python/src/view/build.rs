//! Running a view build on a worker thread under the call's token, starting it as a Task, and reading its arguments.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::pyclass::PyClass;
use pyo3::pyclass_init::PyClassInitializer;
use the::ir::EventKind;
use the::store::Cancel;
use the::train::catalog::ProtocolName;
use the::view::{Containment, Epoch, Policy, Protocol, Signal, Split, View, ViewError as Error};

use super::{reference, to_py_view};
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::choice::Choice;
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

/// The epoch spec `View.epochs` takes its arguments as; their names were read where they crossed.
pub(super) fn epoch_spec(
  Choice(anchor): Choice<EventKind>,
  stream: &str,
  window: Option<(i64, i64)>,
  Choice(policy): Choice<Policy>,
  Choice(containment): Choice<Containment>,
) -> Epoch {
  let mut spec = Epoch::new(anchor, stream).policy(policy).containment(containment);

  if let Some((start_ns, end_ns)) = window {
    spec = spec.onset(start_ns, end_ns);
  }

  spec
}

/// The split spec `View.splits` takes its arguments as; the protocol's `percent` and `groups` go where they apply.
pub(super) fn split_spec(
  Choice(protocol): Choice<ProtocolName>,
  Choice(unit): Choice<EventKind>,
  seed: u64,
  percent: u8,
  groups: u8,
) -> Split {
  let protocol = match protocol {
    ProtocolName::Loso => Protocol::Loso,
    ProtocolName::LosoStimulus => Protocol::LosoStimulus { percent },
    ProtocolName::TransferTask => Protocol::TransferTask,
    ProtocolName::Enrollment => Protocol::Enrollment { percent },
    ProtocolName::HoldOutGroups => Protocol::HoldOutGroups { groups },
  };

  Split::new(protocol, unit).seed(seed)
}

/// The signal `View.frame` takes its arguments as.
pub(super) fn signal_of(reference_name: &str, rate: Option<f64>) -> Signal {
  let signal = Signal::default().reference(reference(reference_name));

  match rate {
    Some(hz) => signal.rate(hz),
    None => signal,
  }
}
