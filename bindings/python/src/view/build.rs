//! Running a view build on a worker thread under the call's token, starting it as a Task, opening a view, reading its
//! texts, and reading its arguments: the bodies of `View`'s methods, which stay thin.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::pyclass::PyClass;
use pyo3::pyclass_init::PyClassInitializer;
use the::ir::EventKind;
use the::store::Cancel;
use the::train::catalog::ProtocolName;
use the::view::{Containment, Epoch, Policy, Protocol, Reference, Signal, Split, View, ViewError as Error};

use super::to_py_view;
use crate::cancel::{PyCancel, job_cancel, run_cancellable};
use crate::choice::Choice;
use crate::store::PyStore;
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

/// [`start`] for a build whose result the Python class `C` wraps: the Task's result is that class's object.
///
/// # Errors
///
/// As [`start`].
///
/// # Examples
///
/// Shown through `View.start_epochs`, whose Task gives an `Epochs`.
pub(super) fn start_as<C, T, F>(
  py: Python<'_>,
  view: &Arc<View>,
  cancel: Option<&Bound<'_, PyCancel>>,
  job: F,
) -> PyResult<PyTask>
where
  C: PyClass + Into<PyClassInitializer<C>> + From<T>,
  T: Send + 'static,
  F: FnOnce(&View) -> Result<T, Error> + Send + 'static,
{
  start(py, view, cancel, job, |py, made| object(py, C::from(made)))
}

/// Opens the dataset pinned under `dataset` in `store`, narrowed to `tasks` when given, with the interpreter let go.
///
/// # Errors
///
/// `ViewError` when nothing is pinned under the id or a task is not the dataset's, as [`to_py_view`] maps it.
///
/// # Examples
///
/// Shown through `View(store, 'zuco1', tasks=['NR'])`.
pub(super) fn open(py: Python<'_>, store: &PyStore, dataset: &str, tasks: Option<Vec<String>>) -> PyResult<View> {
  let store = store.inner.clone();

  py.detach(|| -> Result<View, Error> {
    let view = View::open(&store, dataset)?;

    match tasks {
      Some(tasks) => view.tasks(&tasks.iter().map(String::as_str).collect::<Vec<_>>()),
      None => Ok(view),
    }
  })
  .map_err(to_py_view)
}

/// The words of the text with content id `id`, or `None` when the dataset has none under it.
///
/// # Examples
///
/// Shown through `View.text` and `View.texts`: `view.texts(batch.texts)[0] == view.text(batch.texts[0])`.
pub(super) fn text_of(view: &View, id: u64) -> Option<String> {
  view
    .dataset()
    .texts()
    .get(the::ir::ContentId(id))
    .map(|(_, text)| text.to_owned())
}

/// The words of each text in `content_ids` (a `uint64` array or any ints), in order, read with the interpreter let
/// go.
///
/// # Errors
///
/// `TypeError` or `ValueError` when `content_ids` are not integers that fit a `u64`.
///
/// # Examples
///
/// Shown through `View.texts`: `view.texts([])` is `[]`.
pub(super) fn texts_of(
  py: Python<'_>,
  view: &Arc<View>,
  content_ids: &Bound<'_, PyAny>,
) -> PyResult<Vec<Option<String>>> {
  // An empty list is a float array to NumPy, which `ints` refuses as not integers; no ids is no texts.
  let ids = if content_ids.len().is_ok_and(|len| len == 0) {
    Vec::new()
  } else {
    crate::arrays::ints::<u64>(py, "content ids", content_ids)?
  };
  let view = Arc::clone(view);

  Ok(py.detach(move || ids.iter().map(|&id| text_of(&view, id)).collect()))
}

/// A reference by name: `'native'`, `'average'`, or a channel's name.
///
/// # Examples
///
/// Shown through `View.frame(epochs, reference='average')`.
fn reference(name: &str) -> Reference {
  match name {
    "native" => Reference::Native,
    "average" => Reference::Average,
    channel => Reference::Channel(channel.to_owned()),
  }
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
    ProtocolName::HoldOutStimuli => Protocol::HoldOutStimuli { percent },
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
