//! The index views as Python classes: [`PyEpochs`] (`Epochs`), [`PyNan`] (`Nan`), [`PyMasks`] (`Masks`) and
//! [`PySplits`] (`Splits`). Each table is a read-only NumPy array over the mapped artifact.

use std::sync::Arc;

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use serde::Serialize;
use the::store::Outcome;
use the::view::{Epochs, Masks, Nan, Role, Splits};

use super::array::{NdArray, Record, Records, array, table};
use super::{parse, to_py_view};
use crate::convert::{repr, to_python};
use crate::store::to_py;

/// The first eight characters of a hex key: enough to tell artifacts apart in a `repr`.
fn short(key: &str) -> &str {
  key.get(..8).unwrap_or(key)
}

/// The names of the roles, as `Splits.members` and `Frame.role` take them.
pub(crate) const ROLE_NAMES: [&str; 4] = ["train", "validation", "test", "calibration"];

/// A role by name.
///
/// # Errors
///
/// `ValueError` naming the roles.
pub(crate) fn role(name: &str) -> PyResult<Role> {
  parse("role", name, &ROLE_NAMES)
}

/// An outcome as the store serialises it: `'created'`, `'hit'`, `'fetched'` or `'raced'`.
pub(crate) fn outcome(outcome: Outcome) -> String {
  serde_json::to_value(outcome)
    .ok()
    .and_then(|value| value.as_str().map(str::to_owned))
    .unwrap_or_default()
}

/// A serialisable value as plain Python objects.
///
/// # Errors
///
/// A `StoreError` carrying the serialiser's message if it cannot be serialised.
pub(crate) fn record<'py>(py: Python<'py>, value: &impl Serialize) -> PyResult<Bound<'py, PyAny>> {
  to_python(py, &serde_json::to_value(value).map_err(to_py)?)
}

/// One dataset's epochs: which rows of a stream each anchor event contributes, as tables that index THE-IR.
///
/// An epoch is named by its row of `table`, which lists every recording of the dataset whether the view selects it or
/// not; `len()` and the indexes `row` takes count the selected recordings' epochs only.
///
/// Example:
///     >>> epochs = view.epochs('trial', 'eeg')
///     >>> segments = epochs.samples(epochs.row(0))
///     >>> segments[0].shape
///     (500, 64)
#[pyclass(name = "Epochs", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyEpochs {
  /// The Rust epochs.
  pub(crate) inner: Arc<Epochs>,
}

#[pymethods]
impl PyEpochs {
  /// The epochs as Python would describe them: the dataset index, how many, and which artifact.
  ///
  /// Returns:
  ///     The text, with the first eight characters of each key.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Epochs(dataset={}, epochs={}, key={}, outcome={})",
      repr(py, short(&self.inner.dataset().to_hex()))?,
      self.inner.len(),
      repr(py, short(&self.inner.key().to_hex()))?,
      repr(py, outcome(self.inner.outcome()))?
    ))
  }

  /// The artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key().to_hex()
  }

  /// The key of the dataset index the epochs were made over.
  #[getter]
  fn dataset(&self) -> String {
    self.inner.dataset().to_hex()
  }

  /// Whether this call built the artifact (`'created'`) or found it (`'hit'`).
  #[getter]
  fn outcome(&self) -> String {
    outcome(self.inner.outcome())
  }

  /// The spec the epochs were made from: anchor, stream, window, policy and containment.
  #[getter]
  fn spec<'py>(&self, py: Python<'py>) -> PyResult<Record<'py>> {
    record(py, self.inner.spec()).map(Record)
  }

  /// Every recording's epoch rows, `(epochs, len(EPOCH_COLUMNS))` int64: recording, group, first, count, rows.
  #[getter]
  fn table<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Epochs::table)
  }

  /// Every recording's segment rows, `(segments, len(SEGMENT_COLUMNS))` int64: event, span, part, start, rows.
  #[getter]
  fn segments<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Epochs::segments)
  }

  /// Each selected recording's report: what building its epochs kept and refused.
  #[getter]
  fn reports<'py>(&self, py: Python<'py>) -> PyResult<Records<'py>> {
    let reports: Vec<_> = self
      .inner
      .recordings()
      .iter()
      .map(|recording| recording.report().clone())
      .collect();

    record(py, &reports).map(Records)
  }

  /// The row of `table` holding the view's epoch `index`.
  ///
  /// Args:
  ///     index: The epoch's place among the selected recordings' epochs.
  ///
  /// Returns:
  ///     The row, or None past the end.
  fn row(&self, index: usize) -> Option<usize> {
    self.inner.row(index)
  }

  /// The view's index of the epoch at row `row` of `table`: the inverse of `row`.
  ///
  /// Args:
  ///     row: A row of `table`.
  ///
  /// Returns:
  ///     The index, or None for a row of a recording the view does not select.
  fn index_of(&self, row: usize) -> Option<usize> {
    self.inner.index_of(row)
  }

  /// One epoch's samples, segment by segment, each `(rows, channels)` float32 straight from the mapped part.
  ///
  /// Args:
  ///     row: The epoch's row of `table`.
  ///
  /// Returns:
  ///     One read-only array per segment: one, or several under the `concat` policy.
  ///
  /// Raises:
  ///     IndexError: The row is past the table or of a recording the view does not select.
  #[pyo3(signature = (row))]
  fn samples<'py>(&self, py: Python<'py>, row: usize) -> PyResult<Vec<NdArray<'py, f32>>> {
    let (recording, epoch) = self
      .inner
      .at_row(row)
      .ok_or_else(|| PyIndexError::new_err(format!("epoch row {row} is not in the view")))?;

    let (channels, count) = (recording.channels(), recording.segments_of(epoch).len());

    (0..count)
      .map(|at| {
        array(
          py,
          &self.inner,
          |epochs| {
            let (recording, epoch) = epochs
              .at_row(row)
              .ok_or_else(|| PyIndexError::new_err(format!("epoch row {row} is not in the view")))?;

            recording.samples(&recording.segments_of(epoch)[at]).map_err(to_py_view)
          },
          &[channels],
        )
      })
      .collect()
  }

  /// The number of epochs over the selected recordings.
  ///
  /// Returns:
  ///     The count.
  fn __len__(&self) -> usize {
    self.inner.len()
  }
}

/// Where a stream's samples are NaN, as runs per recording and part.
///
/// Example:
///     >>> nan = view.nan('eeg')
///     >>> nan.runs.shape[1]
///     4
#[pyclass(name = "Nan", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyNan {
  /// The Rust NaN runs.
  pub(crate) inner: Arc<Nan>,
}

#[pymethods]
impl PyNan {
  /// The NaN runs as Python would describe them: the stream and which artifact.
  ///
  /// Returns:
  ///     The text, with the first eight characters of the key.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Nan(stream={}, key={}, outcome={})",
      repr(py, self.inner.stream())?,
      repr(py, short(&self.inner.key().to_hex()))?,
      repr(py, outcome(self.inner.outcome()))?
    ))
  }

  /// The stream's name.
  #[getter]
  fn stream(&self) -> &str {
    self.inner.stream()
  }

  /// The artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key().to_hex()
  }

  /// Whether this call built the artifact (`'created'`) or found it (`'hit'`).
  #[getter]
  fn outcome(&self) -> String {
    outcome(self.inner.outcome())
  }

  /// Every run, `(runs, len(RUN_COLUMNS))` int64: recording, part, first element, length in elements.
  #[getter]
  fn runs<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Nan::runs)
  }

  /// Each recording's report: whether it has the stream, its elements and NaN count, its runs.
  #[getter]
  fn reports<'py>(&self, py: Python<'py>) -> PyResult<Records<'py>> {
    record(py, &self.inner.reports()).map(Records)
  }
}

/// Masks over some epochs for a unit kind: what data each unit and epoch has.
///
/// Per unit whether it was fixated and has epochs, per epoch its NaN, and the join between units and epochs.
///
/// A unit is named by its row of `units`, which is also its row of `Splits.unit_rows` for the same unit kind.
///
/// Example:
///     >>> masks = view.masks(epochs, 'trial')
///     >>> masks.epochs_of(0)
///     array([0])
#[pyclass(name = "Masks", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyMasks {
  /// The Rust masks.
  pub(crate) inner: Arc<Masks>,
}

#[pymethods]
impl PyMasks {
  /// The masks as Python would describe them: the unit kind and which artifact.
  ///
  /// Returns:
  ///     The text, with the first eight characters of the key.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Masks(unit={}, key={}, outcome={})",
      repr(py, self.unit())?,
      repr(py, short(&self.inner.key().to_hex()))?,
      repr(py, outcome(self.inner.outcome()))?
    ))
  }

  /// The unit event kind.
  #[getter]
  fn unit(&self) -> &'static str {
    self.inner.unit().name()
  }

  /// The artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key().to_hex()
  }

  /// The key of the epochs artifact the masks are over.
  #[getter]
  fn epochs(&self) -> String {
    self.inner.epochs().to_hex()
  }

  /// Whether this call built the artifact (`'created'`) or found it (`'hit'`).
  #[getter]
  fn outcome(&self) -> String {
    outcome(self.inner.outcome())
  }

  /// Whether the fixated mask exists: the dataset has fixation events.
  #[getter]
  fn has_fixated(&self) -> bool {
    self.inner.has_fixated()
  }

  /// Every unit, `(units, len(MASK_UNIT_COLUMNS))` int64: recording, event, fixations (-1 unknown), epochs.
  #[getter]
  fn units<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Masks::units)
  }

  /// Each epoch's NaN elements and all its elements, `(epochs, 2)` int64, by row of the epochs table.
  #[getter]
  fn nan<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Masks::nan)
  }

  /// Every epoch's NaN runs, `(runs, 3)` int64: epoch row, first element, length.
  #[getter]
  fn runs<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Masks::runs)
  }

  /// Each epoch's unit, as a row of `units`, or -1, by row of the epochs table.
  #[getter]
  fn owners<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    array(py, &self.inner, |masks| Ok(masks.owners()), &[])
  }

  /// The epochs of one unit, as rows of the epochs table, rising.
  ///
  /// Args:
  ///     unit: A row of `units`.
  ///
  /// Returns:
  ///     The rows; empty for a unit without epochs.
  #[pyo3(signature = (unit))]
  fn epochs_of<'py>(&self, py: Python<'py>, unit: usize) -> PyResult<NdArray<'py, i64>> {
    array(py, &self.inner, |masks| Ok(masks.epochs_of(unit)), &[])
  }

  /// Each selected recording's counts: units, fixated, with samples, epochs with NaN, NaN elements.
  #[getter]
  fn reports<'py>(&self, py: Python<'py>) -> PyResult<Records<'py>> {
    record(py, &self.inner.reports()).map(Records)
  }
}

/// A split of a unit kind by a protocol: each fold's held-out subject, validators and members per role.
///
/// Example:
///     >>> splits = view.splits('loso', 'trial')
///     >>> splits.folds[0]['held_out']
///     'P01'
#[pyclass(name = "Splits", module = "thought_embeddings.view", frozen)]
pub(crate) struct PySplits {
  /// The Rust split.
  pub(crate) inner: Arc<Splits>,
}

#[pymethods]
impl PySplits {
  /// The splits as Python would describe them: how many folds, and which artifact.
  ///
  /// Returns:
  ///     The text, with the first eight characters of the key.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Splits(folds={}, key={}, outcome={})",
      self.inner.folds().len(),
      repr(py, short(&self.inner.key().to_hex()))?,
      repr(py, outcome(self.inner.outcome()))?
    ))
  }

  /// The number of folds.
  ///
  /// Returns:
  ///     The count: `len(splits.folds)`.
  fn __len__(&self) -> usize {
    self.inner.folds().len()
  }

  /// One fold's record: who is held out and validates, counts per role, exclusions, overlaps.
  ///
  /// Args:
  ///     fold: The fold's index; negative counts from the end.
  ///
  /// Returns:
  ///     The record, as `splits.folds[fold]` is.
  ///
  /// Raises:
  ///     IndexError: There is no such fold.
  fn __getitem__<'py>(&self, py: Python<'py>, fold: isize) -> PyResult<Record<'py>> {
    let folds = self.inner.folds();
    let at = if fold < 0 {
      fold.checked_add_unsigned(folds.len())
    } else {
      Some(fold)
    }
    .and_then(|at| usize::try_from(at).ok())
    .filter(|&at| at < folds.len())
    .ok_or_else(|| PyIndexError::new_err(format!("fold {fold} of {}", folds.len())))?;

    record(py, &folds[at]).map(Record)
  }

  /// Iterates the folds' records, in order.
  ///
  /// Returns:
  ///     An iterator over `splits.folds`.
  fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
    record(py, &self.inner.folds())?.try_iter()
  }

  /// The artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key().to_hex()
  }

  /// Whether this call built the artifact (`'created'`) or found it (`'hit'`).
  #[getter]
  fn outcome(&self) -> String {
    outcome(self.inner.outcome())
  }

  /// The spec: protocol, unit kind and seed.
  #[getter]
  fn spec<'py>(&self, py: Python<'py>) -> PyResult<Record<'py>> {
    record(py, self.inner.spec()).map(Record)
  }

  /// The folds, in order: who is held out and validates, counts per role, exclusions, overlaps.
  #[getter]
  fn folds<'py>(&self, py: Python<'py>) -> PyResult<Records<'py>> {
    record(py, &self.inner.folds()).map(Records)
  }

  /// The folds the protocol asks for that could not be built, with why.
  #[getter]
  fn skipped<'py>(&self, py: Python<'py>) -> PyResult<Records<'py>> {
    record(py, &self.inner.skipped()).map(Records)
  }

  /// Every unit, `(units, 2)` int64: recording, event; a row here is a row of `Masks.units`.
  #[getter]
  fn unit_rows<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Splits::unit_rows)
  }

  /// Every unit's columns, `(units, 4)` uint32: subject, task, stimulus, has neural samples.
  #[getter]
  fn unit_columns<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    table(py, &self.inner, Splits::unit_columns)
  }

  /// One fold's members in one role, as rows of `unit_rows`, rising.
  ///
  /// Args:
  ///     fold: The fold's index in `folds`.
  ///     role: The role.
  ///
  /// Returns:
  ///     The units; empty for a fold that does not exist.
  #[pyo3(signature = (
    fold,
    role: "typing.Literal['train', 'validation', 'test', 'calibration']",
  ))]
  fn members<'py>(&self, py: Python<'py>, fold: usize, role: &str) -> PyResult<NdArray<'py, u32>> {
    let (role, splits) = (self::role(role)?, Arc::clone(&self.inner));
    let members = py.detach(move || splits.members(fold));

    array(py, &members, |members| Ok(members.role(role)), &[])
  }
}
