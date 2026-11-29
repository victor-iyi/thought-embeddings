//! A fitted transform as a Python class: [`PyFitted`] (`Fitted`).

use std::sync::Arc;

use pyo3::prelude::*;
use the::store::Outcome;
use the::view::{Fitted, Transform};

use super::array::{NdArray, array};
use super::frame::basis;
use super::{FitReportHint, Typed};
use crate::choice::Choice;
use crate::convert::{plain, repr};

/// A fitted transform: applied by `Frame.pack` in the frame it was fitted in only.
///
/// Example:
///     >>> fit = frame.fit('zscore')
///     >>> fit.basis
///     'train_split'
#[pyclass(name = "Fitted", module = "thought_embeddings.view", frozen)]
pub(crate) struct PyFitted {
  /// The Rust fit.
  pub(crate) inner: Arc<Fitted>,
}

#[pymethods]
impl PyFitted {
  /// The fit as Python would describe it: what it saw, the frame it belongs to and which artifact.
  ///
  /// Returns:
  ///     The text, with the first eight characters of each key.
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    let (frame, key) = (self.inner.frame().to_hex(), self.inner.key().to_hex());

    Ok(format!(
      "Fitted(basis={}, frame={}, key={}, outcome={})",
      repr(py, basis(self.inner.basis()))?,
      repr(py, frame.get(..8).unwrap_or(&frame))?,
      repr(py, key.get(..8).unwrap_or(&key))?,
      repr(py, self.inner.outcome().name())?
    ))
  }

  /// The artifact's key, as 64 hex characters.
  #[getter]
  fn key(&self) -> String {
    self.inner.key().to_hex()
  }

  /// Whether this call built the artifact (`'created'`) or found it (`'hit'`).
  #[getter]
  fn outcome(&self) -> Choice<Outcome> {
    Choice(self.inner.outcome())
  }

  /// The id of the frame it was fitted in.
  #[getter]
  fn frame(&self) -> String {
    self.inner.frame().to_hex()
  }

  /// What the fit saw, as Verdict names it: `train_split`, `enrollment` or `unsplit`.
  ///
  /// `enrollment` means the held-out subject's own epochs too; `unsplit`, a frame outside any fold.
  #[getter]
  fn basis(&self) -> String {
    basis(self.inner.basis())
  }

  /// The fit's report: spec, basis, frame, channels, rate, and what each group saw.
  #[getter]
  fn report<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, FitReportHint>> {
    plain(py, self.inner.report()).map(Typed::new)
  }

  /// Each group's subject (a row of `Frame.subjects`), or `UNSET` for the pooled group.
  #[getter]
  fn groups<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.inner, |fitted| Ok(fitted.groups()), &[])
  }

  /// One group's shift, one value per channel: the means a z-score subtracts, zeros for an alignment.
  ///
  /// Args:
  ///     group: The group's index in `groups`.
  ///
  /// Returns:
  ///     The shift, float32.
  #[pyo3(signature = (group = 0))]
  fn shift<'py>(&self, py: Python<'py>, group: usize) -> PyResult<NdArray<'py, f32>> {
    self.check(group)?;

    array(py, &self.inner, |fitted| Ok(fitted.shift(group)), &[])
  }

  /// One group's scales (a z-score, one per channel) or matrix (an alignment, channels by channels).
  ///
  /// Args:
  ///     group: The group's index in `groups`.
  ///
  /// Returns:
  ///     The scales or the matrix, float32.
  #[pyo3(signature = (group = 0))]
  fn matrix<'py>(&self, py: Python<'py>, group: usize) -> PyResult<NdArray<'py, f32>> {
    self.check(group)?;

    let trailing = match self.inner.report().fit.transform() {
      Transform::ZScore => vec![],
      Transform::Euclidean { .. } => vec![self.inner.report().channels.len()],
    };

    array(py, &self.inner, |fitted| Ok(fitted.matrix(group)), &trailing)
  }
}

impl PyFitted {
  /// Refuses a group the fit does not have.
  ///
  /// # Errors
  ///
  /// `IndexError` naming the groups.
  fn check(&self, group: usize) -> PyResult<()> {
    if group < self.inner.groups().len() {
      return Ok(());
    }

    Err(pyo3::exceptions::PyIndexError::new_err(format!(
      "the fit has {} groups, not group {group}",
      self.inner.groups().len()
    )))
  }
}
