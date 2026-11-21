//! `thought_embeddings.view`: views over THE-IR for any dataset, as Python classes that mirror the Rust crate
//! `the-view` one for one ([`PyView`], epochs, NaN runs, masks, splits, frames, fits, batches).
//!
//! Every table crosses as a read-only NumPy array over the mapped artifact or the Rust buffer, without a copy (see
//! [`array`]). Every call that reads or builds releases the interpreter, and every build runs on a worker thread that
//! Ctrl-C stops. Names that are closed sets (event kinds,
//! policies, protocols, roles, references) cross as the lower-case strings the Rust types serialise to.

mod ahead;
mod array;
mod band;
mod batch;
mod build;
mod fitted;
mod fixtures;
mod folds;
mod frame;
mod hinted;
mod prepare;
mod tables;

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::de::DeserializeOwned;
use the::ir::{EventKind, StreamKind};
use the::view::{Reference, View, ViewError as Error};

pub(crate) use ahead::PyPackAhead;
pub(crate) use array::{Exported, NdArray, Record, Records, array, array_shaped};
pub(crate) use band::PyBandPower;
pub(crate) use batch::PyBatch;
pub(crate) use fitted::PyFitted;
pub(crate) use fixtures::synthetic;
pub(crate) use folds::{Asked, PyFoldFrame};
pub(crate) use frame::PyFrame;
pub(crate) use hinted::{Hint, Typed, dict_hint, tuple_hint};
pub(crate) use prepare::{PyPrepared, folds_of};
pub(crate) use tables::{PyEpochs, PyMasks, PyNan, PySplits, ROLE_NAMES, outcome, role};

use build::{build, epoch_spec, object, signal_of, split_spec, start};
use prepare::{Request, Wanted};

use crate::cancel::PyCancel;
use crate::convert::plain;
use crate::error::native_error;
use crate::ir::to_py_ir;
use crate::store::{PyStore, to_py};
use crate::task::PyTask;

native_error! {
  /// An error raised by a view: a request it cannot meet, or a fit applied in another frame.
  ///
  /// Also raised for a capability or stream the dataset lacks.
  ///
  /// Store and IR failures raise `StoreError` and `IrError` instead.
  ///
  /// Example:
  ///     >>> try:
  ///     ...     view.stream('audio')
  ///     ... except thought_embeddings.view.ViewError as error:
  ///     ...     print(type(error).__name__)
  ///     ViewError
  ViewError in "thought_embeddings.view";

  /// Creates the error with its message, as Python code raising it would.
  ///
  /// Args:
  ///     message: The text `str(error)` returns.
  ///
  /// Example:
  ///     >>> str(ViewError('no such task'))
  ///     'no such task'
  new;

  /// The view's message, unchanged.
  ///
  /// Returns:
  ///     The message the error was raised with.
  str;
}

/// Maps a view error to its Python exception: store and IR failures and cancellations keep their own classes.
pub(crate) fn to_py_view(error: Error) -> PyErr {
  match error {
    Error::Store(error) => to_py(error),
    // The store's own class, as before the view had a variant of its own for it.
    Error::Cancelled => to_py(the::store::StoreError::Cancelled),
    Error::Ir(error) => to_py_ir(error),
    other => PyErr::new::<ViewError, _>(other.to_string()),
  }
}

/// `name` read as the closed set `T` serialises to, or a `ValueError` naming `what` and the choices.
///
/// # Errors
///
/// `ValueError` if `name` is not one of `choices`.
pub(crate) fn parse<T: DeserializeOwned>(what: &str, name: &str, choices: &[&str]) -> PyResult<T> {
  serde_json::from_value(serde_json::Value::String(name.to_owned()))
    .map_err(|_| PyValueError::new_err(format!("unknown {what} {name:?}; choose one of {}", choices.join(", "))))
}

/// An event kind by name.
///
/// # Errors
///
/// `ValueError` naming the kinds.
pub(crate) fn event_kind(name: &str) -> PyResult<EventKind> {
  EventKind::from_name(name).ok_or_else(|| {
    let names: Vec<&str> = EventKind::ALL.iter().map(|kind| kind.name()).collect();
    PyValueError::new_err(format!(
      "unknown event kind {name:?}; choose one of {}",
      names.join(", ")
    ))
  })
}

/// A reference by name: `'native'`, `'average'`, or a channel's name.
pub(crate) fn reference(name: &str) -> Reference {
  match name {
    "native" => Reference::Native,
    "average" => Reference::Average,
    channel => Reference::Channel(channel.to_owned()),
  }
}

/// One dataset in a store, narrowed to the recordings a study uses: every view is made from it.
///
/// Each recording is opened once, when a view first needs it, and kept; the views asked for last stay open, so asking
/// again costs a store lookup. Views are built once per spec on all cores and found in the store after.
///
/// Example:
///     >>> view = View(store, 'zuco1', tasks=['NR'])
///     >>> stream = view.stream('neural')
///     >>> epochs = view.epochs('fixation', stream, policy='largest')
#[pyclass(name = "View", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyView {
  /// The Rust view.
  pub(crate) inner: Arc<View>,
}

#[pymethods]
impl PyView {
  /// Opens the dataset pinned under `dataset` in `store`, optionally narrowed to some tasks.
  ///
  /// Args:
  ///     store: The store holding the dataset; views are written to it.
  ///     dataset: The dataset id, such as `'zuco1'`.
  ///     tasks: The tasks to keep, as the dataset's index names them; all of them when None.
  ///
  /// Raises:
  ///     ViewError: Nothing is pinned under the id, or a task is not the dataset's.
  ///     IrError: The pinned index is lost or does not read.
  ///
  /// Example:
  ///     >>> View(store, 'zuco1').dataset
  ///     'zuco1'
  #[new]
  #[pyo3(signature = (store, dataset, *, tasks = None))]
  fn new(py: Python<'_>, store: &PyStore, dataset: &str, tasks: Option<Vec<String>>) -> PyResult<Self> {
    let store = store.inner.clone();

    let view = py
      .detach(|| -> Result<View, Error> {
        let view = View::open(&store, dataset)?;

        match tasks {
          Some(tasks) => view.tasks(&tasks.iter().map(String::as_str).collect::<Vec<_>>()),
          None => Ok(view),
        }
      })
      .map_err(to_py_view)?;

    Ok(Self { inner: Arc::new(view) })
  }

  /// The dataset's id.
  #[getter]
  fn dataset(&self) -> &str {
    &self.inner.dataset().index().card.id
  }

  /// The dataset index artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key().to_hex()
  }

  /// The selected recordings' index entries, in index order.
  ///
  /// Returns:
  ///     One dict per recording: its key, identity, streams and event counts.
  #[getter]
  fn recordings<'py>(&self, py: Python<'py>) -> PyResult<Records<'py>> {
    let entries: Vec<_> = self.inner.recordings().collect();

    plain(py, &entries).map(Records)
  }

  /// The name of the one stream of a kind the selected recordings have.
  ///
  /// Code that asks for it need not know what a dataset calls its streams.
  ///
  /// Args:
  ///     kind: The stream kind.
  ///
  /// Returns:
  ///     The stream's name, such as `'eeg'`.
  ///
  /// Raises:
  ///     ViewError: No stream of that kind, or several under different names.
  ///
  /// Example:
  ///     >>> view.stream('neural')
  ///     'eeg'
  #[pyo3(signature = (kind: "typing.Literal['neural', 'gaze', 'audio', 'auxiliary']") -> "str")]
  fn stream(&self, kind: &str) -> PyResult<String> {
    let kind =
      StreamKind::from_name(kind).ok_or_else(|| PyValueError::new_err(format!("unknown stream kind {kind:?}")))?;

    self.inner.stream(kind).map(str::to_owned).map_err(to_py_view)
  }

  /// The words of a text, by its content id (a frame's or a batch's `texts`).
  ///
  /// Args:
  ///     content_id: The text's content id.
  ///
  /// Returns:
  ///     The text, or None if the dataset has no text under that id.
  ///
  /// Example:
  ///     >>> view.text(batch.texts[0])
  ///     'The cat sat.'
  fn text(&self, content_id: u64) -> Option<String> {
    self
      .inner
      .dataset()
      .texts()
      .get(the::ir::ContentId(content_id))
      .map(|(_, text)| text.to_owned())
  }

  /// The words of several texts, by content id: one call for what `text` answers one id at a time.
  ///
  /// Args:
  ///     content_ids: The texts' content ids: a `uint64` array (a frame's or a batch's `texts`) or any ints.
  ///
  /// Returns:
  ///     One entry per id, in order: the text, or None where the dataset has none under that id.
  ///
  /// Example:
  ///     >>> view.texts(batch.texts)[0]
  ///     'The cat sat.'
  fn texts(&self, py: Python<'_>, content_ids: &Bound<'_, PyAny>) -> PyResult<Vec<Option<String>>> {
    // An empty list is a float array to NumPy, which `ints` refuses as not integers; no ids is no texts.
    let ids = if content_ids.len().is_ok_and(|len| len == 0) {
      Vec::new()
    } else {
      crate::arrays::ints::<u64>(py, "content ids", content_ids)?
    };
    let view = Arc::clone(&self.inner);

    Ok(py.detach(move || {
      ids
        .iter()
        .map(|&id| {
          view
            .dataset()
            .texts()
            .get(the::ir::ContentId(id))
            .map(|(_, text)| text.to_owned())
        })
        .collect()
    }))
  }

  /// The epochs of an anchor event kind in a stream: built once over every recording, mapped after.
  ///
  /// Args:
  ///     anchor: The event kind each epoch is anchored on.
  ///     stream: The stream's name (see `stream`).
  ///     window: `(start_ns, end_ns)` around each anchor's onset; the anchor's own extent when None.
  ///     policy: Which of the anchors sharing a parent make epochs: all, the first, the largest, or all concatenated.
  ///     containment: Whether anchors with an extent outside their ancestors' are excluded or kept (and flagged).
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The epochs.
  ///
  /// Raises:
  ///     ViewError: The dataset lacks the capability or some recordings lack the stream; nothing was computed.
  ///
  /// Example:
  ///     >>> epochs = view.epochs('fixation', 'eeg', policy='largest')
  ///     >>> epochs.outcome
  ///     'created'
  #[pyo3(signature = (
    anchor: "typing.Literal['sentence', 'word', 'fixation', 'word_onset', 'trial']",
    stream,
    *,
    window = None,
    policy: "typing.Literal['all', 'first', 'largest', 'concat']" = "all",
    containment: "typing.Literal['exclude', 'keep']" = "exclude",
    cancel = None,
  ) -> "Epochs")]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn epochs(
    &self,
    py: Python<'_>,
    anchor: &str,
    stream: &str,
    window: Option<(i64, i64)>,
    policy: &str,
    containment: &str,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyEpochs> {
    let spec = epoch_spec(anchor, stream, window, policy, containment)?;
    let epochs = build(py, &self.inner, cancel, move |view| view.epochs(&spec))?;

    Ok(PyEpochs {
      inner: Arc::new(epochs),
    })
  }

  /// Starts `epochs` and returns its `Task` at once: the build runs on a Task thread.
  ///
  /// Args:
  ///     anchor: The event kind each epoch is anchored on.
  ///     stream: The stream's name.
  ///     window: `(start_ns, end_ns)` around each anchor's onset, or the anchor's own extent.
  ///     policy: Which of the anchors sharing a parent make epochs.
  ///     containment: Whether anchors with an extent outside their ancestors' are excluded or kept.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Epochs` `epochs` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (anchor, stream, *, window = None, policy = "all", containment = "exclude", cancel = None))]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn start_epochs(
    &self,
    py: Python<'_>,
    anchor: &str,
    stream: &str,
    window: Option<(i64, i64)>,
    policy: &str,
    containment: &str,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let spec = epoch_spec(anchor, stream, window, policy, containment)?;

    start(
      py,
      &self.inner,
      cancel,
      move |view| view.epochs(&spec),
      |py, epochs| {
        object(
          py,
          PyEpochs {
            inner: Arc::new(epochs),
          },
        )
      },
    )
  }

  /// Where a stream's samples are NaN, as runs: found by reading each recording's samples once, then mapped.
  ///
  /// Args:
  ///     stream: The stream's name.
  ///     cancel: Stops the scan when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The NaN runs.
  ///
  /// Example:
  ///     >>> view.nan('eeg').runs.shape[1]
  ///     4
  #[pyo3(signature = (stream, *, cancel = None) -> "Nan")]
  fn nan(&self, py: Python<'_>, stream: &str, cancel: Option<&Bound<'_, PyCancel>>) -> PyResult<PyNan> {
    let stream = stream.to_owned();
    let nan = build(py, &self.inner, cancel, move |view| view.nan(&stream))?;

    Ok(PyNan { inner: Arc::new(nan) })
  }

  /// Starts `nan` and returns its `Task` at once: the scan runs on a Task thread.
  ///
  /// Args:
  ///     stream: The stream's name.
  ///     cancel: Stops the scan when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Nan` `nan` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (stream, *, cancel = None))]
  fn start_nan(&self, py: Python<'_>, stream: &str, cancel: Option<&Bound<'_, PyCancel>>) -> PyResult<PyTask> {
    let stream = stream.to_owned();

    start(
      py,
      &self.inner,
      cancel,
      move |view| view.nan(&stream),
      |py, nan| object(py, PyNan { inner: Arc::new(nan) }),
    )
  }

  /// The masks over some epochs for a unit event kind.
  ///
  /// They say which units were fixated and have epochs, each epoch's NaN, and the join between units and epochs.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     unit: The unit event kind (words under fixation epochs, trials under trial epochs).
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The masks.
  ///
  /// Example:
  ///     >>> masks = view.masks(epochs, 'word')
  #[pyo3(signature = (
    epochs,
    unit: "typing.Literal['sentence', 'word', 'fixation', 'word_onset', 'trial']",
    *,
    cancel = None,
  ) -> "Masks")]
  fn masks(
    &self,
    py: Python<'_>,
    epochs: &PyEpochs,
    unit: &str,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyMasks> {
    let (epochs, unit) = (Arc::clone(&epochs.inner), event_kind(unit)?);
    let masks = build(py, &self.inner, cancel, move |view| view.masks(&epochs, unit))?;

    Ok(PyMasks { inner: Arc::new(masks) })
  }

  /// Starts `masks` and returns its `Task` at once: the build runs on a Task thread.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     unit: The unit event kind.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Masks` `masks` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (epochs, unit, *, cancel = None))]
  fn start_masks(
    &self,
    py: Python<'_>,
    epochs: &PyEpochs,
    unit: &str,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let (epochs, unit) = (Arc::clone(&epochs.inner), event_kind(unit)?);

    start(
      py,
      &self.inner,
      cancel,
      move |view| view.masks(&epochs, unit),
      |py, masks| object(py, PyMasks { inner: Arc::new(masks) }),
    )
  }

  /// The split a protocol makes of a unit kind: which units train, validate, test or calibrate in each fold.
  ///
  /// Args:
  ///     protocol: Leave one subject out; the same on held-out stimuli; train on one task and test on another; or
  ///         calibrate on some of the held-out subject's stimuli and test on the rest.
  ///     unit: The unit event kind a fold assigns roles to.
  ///     seed: The seed of every choice the protocol makes.
  ///     percent: The share of stimuli held out (`loso_stimulus`) or used to calibrate (`enrollment`), 1 to 99.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The split.
  ///
  /// Example:
  ///     >>> splits = view.splits('loso', 'sentence', seed=0)
  ///     >>> len(splits.folds) == len({entry['id']['subject'] for entry in view.recordings})
  ///     True
  #[pyo3(signature = (
    protocol: "typing.Literal['loso', 'loso_stimulus', 'transfer_task', 'enrollment']",
    unit: "typing.Literal['sentence', 'word', 'fixation', 'word_onset', 'trial']",
    *,
    seed = 0,
    percent = 20,
    cancel = None,
  ) -> "Splits")]
  fn splits(
    &self,
    py: Python<'_>,
    protocol: &str,
    unit: &str,
    seed: u64,
    percent: u8,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PySplits> {
    let spec = split_spec(protocol, unit, seed, percent)?;
    let splits = build(py, &self.inner, cancel, move |view| view.splits(&spec))?;

    Ok(PySplits {
      inner: Arc::new(splits),
    })
  }

  /// Starts `splits` and returns its `Task` at once: the build runs on a Task thread.
  ///
  /// Args:
  ///     protocol: How subjects, stimuli or tasks are held out.
  ///     unit: The unit event kind a fold assigns roles to.
  ///     seed: The seed of every choice the protocol makes.
  ///     percent: The share of stimuli held out or used to calibrate, 1 to 99.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Splits` `splits` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (protocol, unit, *, seed = 0, percent = 20, cancel = None))]
  fn start_splits(
    &self,
    py: Python<'_>,
    protocol: &str,
    unit: &str,
    seed: u64,
    percent: u8,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let spec = split_spec(protocol, unit, seed, percent)?;

    start(
      py,
      &self.inner,
      cancel,
      move |view| view.splits(&spec),
      |py, splits| {
        object(
          py,
          PySplits {
            inner: Arc::new(splits),
          },
        )
      },
    )
  }

  /// The frame that reads some epochs one way: kept channels, against a reference, at a rate.
  ///
  /// A neural stream keeps its neural channels; another stream keeps every channel.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     reference: `'native'` (as released), `'average'` (the common average), or a kept channel's name.
  ///     rate: The rate in Hz to resample every recording to (each once, stored); the recordings' own when None.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The frame, outside any fold (see `Frame.fold`).
  ///
  /// Raises:
  ///     ViewError: The kept channels differ between recordings, the reference is not a good kept channel, the
  ///         rates differ and no rate is given, or the rate cannot be reached.
  ///
  /// Example:
  ///     >>> frame = view.frame(epochs, reference='average', rate=250)
  ///     >>> frame.rate_hz
  ///     250.0
  #[pyo3(signature = (epochs, *, reference = "native", rate = None, cancel = None) -> "Frame")]
  fn frame(
    &self,
    py: Python<'_>,
    epochs: &PyEpochs,
    reference: &str,
    rate: Option<f64>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyFrame> {
    let (epochs, signal) = (Arc::clone(&epochs.inner), signal_of(reference, rate));
    let frame = build(py, &self.inner, cancel, move |view| view.frame(&epochs, &signal))?;

    Ok(PyFrame { inner: Arc::new(frame) })
  }

  /// Starts `frame` and returns its `Task` at once: the build runs on a Task thread.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     reference: `'native'`, `'average'`, or a kept channel's name.
  ///     rate: The rate in Hz to resample every recording to, or the recordings' own.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Frame` `frame` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (epochs, *, reference = "native", rate = None, cancel = None))]
  fn start_frame(
    &self,
    py: Python<'_>,
    epochs: &PyEpochs,
    reference: &str,
    rate: Option<f64>,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let (epochs, signal) = (Arc::clone(&epochs.inner), signal_of(reference, rate));

    start(
      py,
      &self.inner,
      cancel,
      move |view| view.frame(&epochs, &signal),
      |py, frame| object(py, PyFrame { inner: Arc::new(frame) }),
    )
  }

  /// Every view of a fold set-up in one call: epochs, NaN runs, masks, split and frame, then the fit or the folds.
  ///
  /// The views that need nothing of each other are built side by side. With `fold` the frame is inside that fold and
  /// `fitted` is the transform fitted in it; with `folds` (`'all'` or fold indexes) `folds` holds each fold's frame
  /// and fit, in the order given, and `frame` is the base frame; with neither a transform is fitted in the unsplit
  /// frame. Every artifact is the one the single calls make.
  ///
  /// Args:
  ///     anchor: The event kind each epoch is anchored on.
  ///     stream: The stream's name.
  ///     unit: The unit event kind of the masks and the split.
  ///     window: `(start_ns, end_ns)` around each anchor's onset; the anchor's own extent when None.
  ///     policy: Which of the anchors sharing a parent make epochs.
  ///     containment: Whether anchors with an extent outside their ancestors' are excluded or kept.
  ///     protocol: How the split holds subjects, stimuli or tasks out.
  ///     seed: The seed of every choice the protocol makes.
  ///     percent: The share of stimuli held out or used to calibrate, 1 to 99.
  ///     reference: `'native'`, `'average'`, or a kept channel's name.
  ///     rate: The rate in Hz to resample every recording to, or the recordings' own.
  ///     fold: The one fold to put the frame in.
  ///     folds: The folds to prepare, or `'all'`.
  ///     transform: `zscore` or `euclidean`, fitted in the frame or in each fold's frame.
  ///     roles: The roles whose epochs each fit sees, as `Frame.fit` takes them.
  ///     per: Pool every subject, or fit each on its own.
  ///     shrinkage: For `euclidean`, how far the covariance is pulled toward its mean eigenvalue, 0 to 1.
  ///     cancel: Stops the build when fired; Ctrl-C fires only the call's own child of it.
  ///
  /// Returns:
  ///     The prepared views.
  ///
  /// Raises:
  ///     ValueError: `fold` and `folds` are both given, or an argument is unknown; nothing was computed.
  ///     ViewError: A view cannot be built; the first failing view, in build order, is the one reported.
  ///
  /// Example:
  ///     >>> prepared = view.prepare('trial', 'eeg', unit='trial', folds='all', transform='zscore')
  ///     >>> len(prepared.folds) == len(prepared.splits.folds)
  ///     True
  #[pyo3(signature = (
    anchor: "typing.Literal['sentence', 'word', 'fixation', 'word_onset', 'trial']",
    stream,
    *,
    unit: "typing.Literal['sentence', 'word', 'fixation', 'word_onset', 'trial']",
    window = None,
    policy: "typing.Literal['all', 'first', 'largest', 'concat']" = "all",
    containment: "typing.Literal['exclude', 'keep']" = "exclude",
    protocol: "typing.Literal['loso', 'loso_stimulus', 'transfer_task', 'enrollment']" = "loso",
    seed = 0,
    percent = 20,
    reference = "native",
    rate = None,
    fold = None,
    folds: "typing.Iterable[int] | typing.Literal['all'] | None" = None,
    transform: "typing.Literal['zscore', 'euclidean'] | None" = None,
    roles: "typing.Literal['train', 'validation', 'test', 'calibration'] | typing.Iterable[str] | None" = None,
    per: "typing.Literal['pool', 'subject'] | None" = None,
    shrinkage = 0.0,
    cancel = None,
  ) -> "Prepared")]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn prepare(
    &self,
    py: Python<'_>,
    anchor: &str,
    stream: &str,
    unit: &str,
    window: Option<(i64, i64)>,
    policy: &str,
    containment: &str,
    protocol: &str,
    seed: u64,
    percent: u8,
    reference: &str,
    rate: Option<f64>,
    fold: Option<usize>,
    folds: Option<&Bound<'_, PyAny>>,
    transform: Option<&str>,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<&str>,
    shrinkage: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyPrepared> {
    let request = Request::parse(&Wanted {
      anchor,
      stream,
      unit,
      window,
      policy,
      containment,
      protocol,
      seed,
      percent,
      reference,
      rate,
      fold,
      folds,
      transform,
      roles,
      per,
      shrinkage,
    })?;

    let done = build(py, &self.inner, cancel, move |view| request.run(view))?;

    PyPrepared::of(py, done)
  }

  /// Starts `prepare` and returns its `Task` at once: every view is built on a Task thread.
  ///
  /// It takes `prepare`'s arguments and its result is `prepare`'s, from the running loop.
  ///
  /// Args:
  ///     anchor: The event kind each epoch is anchored on.
  ///     stream: The stream's name.
  ///     unit: The unit event kind of the masks and the split.
  ///     window: `(start_ns, end_ns)` around each anchor's onset, or the anchor's own extent.
  ///     policy: Which of the anchors sharing a parent make epochs.
  ///     containment: Whether anchors with an extent outside their ancestors' are excluded or kept.
  ///     protocol: How the split holds subjects, stimuli or tasks out.
  ///     seed: The seed of every choice the protocol makes.
  ///     percent: The share of stimuli held out or used to calibrate.
  ///     reference: `'native'`, `'average'`, or a kept channel's name.
  ///     rate: The rate in Hz to resample every recording to, or the recordings' own.
  ///     fold: The one fold to put the frame in.
  ///     folds: The folds to prepare, or `'all'`.
  ///     transform: `zscore` or `euclidean`.
  ///     roles: The roles whose epochs each fit sees.
  ///     per: Pool every subject, or fit each on its own.
  ///     shrinkage: For `euclidean`, the covariance shrinkage.
  ///     cancel: Stops the build when fired.
  ///
  /// Returns:
  ///     The Task, whose result is the `Prepared` `prepare` returns.
  ///
  /// Raises:
  ///     RuntimeError: No event loop is running in this thread.
  #[pyo3(signature = (
    anchor,
    stream,
    *,
    unit,
    window = None,
    policy = "all",
    containment = "exclude",
    protocol = "loso",
    seed = 0,
    percent = 20,
    reference = "native",
    rate = None,
    fold = None,
    folds = None,
    transform = None,
    roles = None,
    per = None,
    shrinkage = 0.0,
    cancel = None,
  ))]
  #[expect(clippy::too_many_arguments, reason = "the keyword-only options of the Python call")]
  fn start_prepare(
    &self,
    py: Python<'_>,
    anchor: &str,
    stream: &str,
    unit: &str,
    window: Option<(i64, i64)>,
    policy: &str,
    containment: &str,
    protocol: &str,
    seed: u64,
    percent: u8,
    reference: &str,
    rate: Option<f64>,
    fold: Option<usize>,
    folds: Option<&Bound<'_, PyAny>>,
    transform: Option<&str>,
    roles: Option<&Bound<'_, PyAny>>,
    per: Option<&str>,
    shrinkage: f64,
    cancel: Option<&Bound<'_, PyCancel>>,
  ) -> PyResult<PyTask> {
    let request = Request::parse(&Wanted {
      anchor,
      stream,
      unit,
      window,
      policy,
      containment,
      protocol,
      seed,
      percent,
      reference,
      rate,
      fold,
      folds,
      transform,
      roles,
      per,
      shrinkage,
    })?;

    start(
      py,
      &self.inner,
      cancel,
      move |view| request.run(view),
      |py, done| object(py, PyPrepared::of(py, done)?),
    )
  }

  /// The view as Python would spell its constructor call.
  ///
  /// Returns:
  ///     The text.
  fn __repr__(&self) -> String {
    format!(
      "View(dataset={:?}, recordings={})",
      self.dataset(),
      self.inner.recordings().count()
    )
  }
}
