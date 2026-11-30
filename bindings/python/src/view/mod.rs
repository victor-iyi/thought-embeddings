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
mod builds;
mod error;
mod fitted;
mod fixtures;
mod folds;
mod frame;
mod hinted;
mod prepare;
mod records;
mod setup;
mod tables;

use std::sync::Arc;

use pyo3::prelude::*;
use the::ir::StreamKind;
use the::view::View;

pub(crate) use ahead::PyPackAhead;
pub(crate) use array::{Exported, NdArray, array, array_shaped};
pub(crate) use band::PyBandPower;
pub(crate) use batch::PyBatch;
pub(crate) use error::{ViewError, to_py_view};
pub(crate) use fitted::PyFitted;
pub(crate) use fixtures::{SyntheticKind, synthetic};
pub(crate) use folds::{Asked, PyFoldFrame};
pub(crate) use frame::PyFrame;
pub(crate) use hinted::{Given, Hint, JsonMappingHint, JsonObjectHint, Typed, dict_hint, record_hint, tuple_hint};
pub(crate) use prepare::{PyPrepared, TransformName, folds_of};
pub(crate) use records::{
  BandReportHint, EpochReportsHint, EpochSpecHint, FitReportHint, FoldHint, FoldIteratorHint, FoldsHint,
  MaskReportsHint, NanReportsHint, SkippedFoldsHint, SplitSpecHint,
};
pub(crate) use tables::{PyEpochs, PyMasks, PyNan, PySplits};

use build::{open, text_of, texts_of};
use records::RecordingEntriesHint;

use crate::choice::Choice;
use crate::convert::plain;
use crate::store::PyStore;

// The class's methods sit in three `#[pymethods]` blocks: what the view is (here), the views built one per call
// (`builds`), and every view of a fold set-up in one call (`setup`).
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
    let view = open(py, store, dataset, tasks)?;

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
  fn recordings<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, RecordingEntriesHint>> {
    let entries: Vec<_> = self.inner.recordings().collect();

    plain(py, &entries).map(Typed::new)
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
  fn stream(&self, kind: Choice<StreamKind>) -> PyResult<String> {
    self.inner.stream(kind.0).map(str::to_owned).map_err(to_py_view)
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
    text_of(&self.inner, content_id)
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
    texts_of(py, &self.inner, content_ids)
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
