//! [`PyMasks`] (`Masks`): what data each unit and epoch has.
//!
//! # Examples
//!
//! Shown in use by `tests/view/test_view.py::test_a_fit_is_refused_in_another_fold`.

use std::sync::Arc;

use pyo3::prelude::*;
use the::store::Outcome;
use the::view::Masks;

use super::short;
use crate::choice::Choice;
use crate::convert::{plain, repr};
use crate::view::array::{NdArray, array, table};
use crate::view::{MaskReportsHint, Typed};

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

impl From<Masks> for PyMasks {
  /// The Python class of a masks view just built.
  ///
  /// # Examples
  ///
  /// Shown through `View.masks`, which returns the view it built as this class.
  fn from(masks: Masks) -> Self {
    Self { inner: Arc::new(masks) }
  }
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
      repr(py, self.inner.outcome().name())?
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
  fn outcome(&self) -> Choice<Outcome> {
    Choice(self.inner.outcome())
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
  fn reports<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, MaskReportsHint>> {
    plain(py, &self.inner.reports()).map(Typed::new)
  }
}
