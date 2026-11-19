//! `thought_embeddings.view`: views over THE-IR for any dataset, as Python classes that mirror the Rust crate
//! `the-view` one for one ([`PyView`], epochs, NaN runs, masks, splits, frames, fits, batches).
//!
//! Every table crosses as a read-only NumPy array over the mapped artifact or the Rust buffer, without a copy (see
//! [`array`]). Every call that reads or builds releases the interpreter, and every build runs on a worker thread that
//! Ctrl-C stops. Names that are closed sets (event kinds,
//! policies, protocols, roles, references) cross as the lower-case strings the Rust types serialise to.

mod array;
mod band;
mod batch;
mod fitted;
mod frame;
mod tables;

use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::de::DeserializeOwned;
use the::ir::{EventKind, StreamKind};
use the::store::Cancel;
use the::view::{Epoch, Policy, Protocol, Reference, Signal, Split, View, ViewError as Error, testing};

pub(crate) use array::{Exported, NdArray, Record, Records, array, array_shaped};
pub(crate) use band::PyBandPower;
pub(crate) use batch::PyBatch;
pub(crate) use fitted::PyFitted;
pub(crate) use frame::PyFrame;
pub(crate) use tables::{PyEpochs, PyMasks, PyNan, PySplits, ROLE_NAMES, role};

use crate::cancel::run_cancellable;
use crate::convert::plain;
use crate::error::native_error;
use crate::ir::to_py_ir;
use crate::store::{PyStore, to_py};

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

/// Runs one build of `view` on a worker thread, under a token of its own that Ctrl-C fires.
///
/// A token stays fired, so each call gets a fresh one; the view it builds through shares everything `view` has opened.
///
/// # Errors
///
/// `KeyboardInterrupt` when Ctrl-C stopped the build, and the build's own error, as [`to_py_view`] maps it.
fn build<T, F>(py: Python<'_>, view: &View, job: F) -> PyResult<T>
where
  T: Send + 'static,
  F: FnOnce(&View) -> Result<T, Error> + Send + 'static,
{
  let cancel = Cancel::new();
  let view = view.cancelled_by(&cancel);

  run_cancellable(py, "view", &cancel, to_py_view, move || job(&view))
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

  /// The epochs of an anchor event kind in a stream: built once over every recording, mapped after.
  ///
  /// Args:
  ///     anchor: The event kind each epoch is anchored on.
  ///     stream: The stream's name (see `stream`).
  ///     window: `(start_ns, end_ns)` around each anchor's onset; the anchor's own extent when None.
  ///     policy: Which of the anchors sharing a parent make epochs: all, the first, the largest, or all concatenated.
  ///     containment: Whether anchors with an extent outside their ancestors' are excluded or kept (and flagged).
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
  ) -> "Epochs")]
  fn epochs(
    &self,
    py: Python<'_>,
    anchor: &str,
    stream: &str,
    window: Option<(i64, i64)>,
    policy: &str,
    containment: &str,
  ) -> PyResult<PyEpochs> {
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

    let epochs = build(py, &self.inner, move |view| view.epochs(&spec))?;

    Ok(PyEpochs {
      inner: Arc::new(epochs),
    })
  }

  /// Where a stream's samples are NaN, as runs: found by reading each recording's samples once, then mapped.
  ///
  /// Args:
  ///     stream: The stream's name.
  ///
  /// Returns:
  ///     The NaN runs.
  ///
  /// Example:
  ///     >>> view.nan('eeg').runs.shape[1]
  ///     4
  #[pyo3(signature = (stream) -> "Nan")]
  fn nan(&self, py: Python<'_>, stream: &str) -> PyResult<PyNan> {
    let stream = stream.to_owned();
    let nan = build(py, &self.inner, move |view| view.nan(&stream))?;

    Ok(PyNan { inner: Arc::new(nan) })
  }

  /// The masks over some epochs for a unit event kind.
  ///
  /// They say which units were fixated and have epochs, each epoch's NaN, and the join between units and epochs.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     unit: The unit event kind (words under fixation epochs, trials under trial epochs).
  ///
  /// Returns:
  ///     The masks.
  ///
  /// Example:
  ///     >>> masks = view.masks(epochs, 'word')
  #[pyo3(signature = (epochs, unit: "typing.Literal['sentence', 'word', 'fixation', 'word_onset', 'trial']") -> "Masks")]
  fn masks(&self, py: Python<'_>, epochs: &PyEpochs, unit: &str) -> PyResult<PyMasks> {
    let (epochs, unit) = (Arc::clone(&epochs.inner), event_kind(unit)?);
    let masks = build(py, &self.inner, move |view| view.masks(&epochs, unit))?;

    Ok(PyMasks { inner: Arc::new(masks) })
  }

  /// The split a protocol makes of a unit kind: which units train, validate, test or calibrate in each fold.
  ///
  /// Args:
  ///     protocol: Leave one subject out; the same on held-out stimuli; train on one task and test on another; or
  ///         calibrate on some of the held-out subject's stimuli and test on the rest.
  ///     unit: The unit event kind a fold assigns roles to.
  ///     seed: The seed of every choice the protocol makes.
  ///     percent: The share of stimuli held out (`loso_stimulus`) or used to calibrate (`enrollment`), 1 to 99.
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
  ) -> "Splits")]
  fn splits(&self, py: Python<'_>, protocol: &str, unit: &str, seed: u64, percent: u8) -> PyResult<PySplits> {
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

    let spec = Split::new(protocol, event_kind(unit)?).seed(seed);
    let splits = build(py, &self.inner, move |view| view.splits(&spec))?;

    Ok(PySplits {
      inner: Arc::new(splits),
    })
  }

  /// The frame that reads some epochs one way: kept channels, against a reference, at a rate.
  ///
  /// A neural stream keeps its neural channels; another stream keeps every channel.
  ///
  /// Args:
  ///     epochs: Epochs of this view's dataset.
  ///     reference: `'native'` (as released), `'average'` (the common average), or a kept channel's name.
  ///     rate: The rate in Hz to resample every recording to (each once, stored); the recordings' own when None.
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
  #[pyo3(signature = (epochs, *, reference = "native", rate = None) -> "Frame")]
  fn frame(&self, py: Python<'_>, epochs: &PyEpochs, reference: &str, rate: Option<f64>) -> PyResult<PyFrame> {
    let mut signal = Signal::default().reference(self::reference(reference));

    if let Some(hz) = rate {
      signal = signal.rate(hz);
    }

    let epochs = Arc::clone(&epochs.inner);
    let frame = build(py, &self.inner, move |view| view.frame(&epochs, &signal))?;

    Ok(PyFrame { inner: Arc::new(frame) })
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

/// Builds a small synthetic dataset into a store and pins it under an id, for examples and tests.
///
/// It needs no data and names no real dataset. The kinds are `trials` (three subjects' cued trials with class labels,
/// 64-channel EEG at 1 kHz, no gaze), `trial_cohort` (the same with five subjects, enough for a split), `reading` (two
/// subjects reading three sentences, EEG and gaze at 500 Hz), `readers` (six subjects in two tasks with shared
/// stimuli), `blocks` (trials nested in blocks, with NaN), `dropouts` (three subjects with NaN where samples dropped),
/// and the positioned twins `cap_reading`, `cap_readers` and `cap_trial_cohort`: the same recordings, sample for
/// sample, on a montage with channel positions, which a model needs and the plain fixtures lack.
///
/// The dataset is built into `store` and pinned under the id `dataset`.
///
/// Returns:
///     The dataset index artifact's key, as 64 hex characters.
///
/// Raises:
///     IrError: The dataset could not be written.
///
/// Example:
///     >>> synthetic(store, 'trial_cohort', 'trials')
///     >>> View(store, 'trials').dataset
///     'trials'
#[pyfunction]
#[pyo3(signature = (
  store,
  kind: "typing.Literal['trials', 'trial_cohort', 'reading', 'readers', 'blocks', 'dropouts', 'cap_reading', 'cap_readers', 'cap_trial_cohort']",
  dataset,
) -> "str")]
pub(crate) fn synthetic(py: Python<'_>, store: &PyStore, kind: &str, dataset: &str) -> PyResult<String> {
  let build = match kind {
    "trials" => testing::trials,
    "trial_cohort" => testing::trial_cohort,
    "reading" => testing::reading,
    "readers" => testing::readers,
    "blocks" => testing::blocks,
    "dropouts" => testing::dropouts,
    "cap_reading" => testing::cap_reading,
    "cap_readers" => testing::cap_readers,
    "cap_trial_cohort" => testing::cap_trial_cohort,
    other => {
      return Err(PyValueError::new_err(format!(
        "unknown synthetic dataset {other:?}; choose one of trials, trial_cohort, reading, readers, blocks, \
         dropouts, cap_reading, cap_readers, cap_trial_cohort"
      )));
    }
  };

  let store = store.inner.clone();

  py.detach(move || build(&store, dataset))
    .map(|key| key.to_hex())
    .map_err(to_py_ir)
}
