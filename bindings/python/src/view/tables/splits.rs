//! [`PySplits`] (`Splits`): the folds of a unit kind under a protocol.
//!
//! # Examples
//!
//! Shown in use by `tests/view/test_ergonomics.py::test_a_frame_has_a_length_and_splits_iterate_their_folds`.

use std::sync::Arc;

use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use the::store::Outcome;
use the::view::{Role, Splits};

use super::short;
use crate::choice::Choice;
use crate::convert::{plain, repr};
use crate::view::array::{NdArray, array, table};
use crate::view::{FoldHint, FoldIteratorHint, FoldsHint, SkippedFoldsHint, SplitSpecHint, Typed};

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

impl From<Splits> for PySplits {
  /// The Python class of a splits view just built.
  ///
  /// # Examples
  ///
  /// Shown through `View.splits`, which returns the view it built as this class.
  fn from(splits: Splits) -> Self {
    Self {
      inner: Arc::new(splits),
    }
  }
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
      repr(py, self.inner.outcome().name())?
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
  fn __getitem__<'py>(&self, py: Python<'py>, fold: isize) -> PyResult<Typed<'py, FoldHint>> {
    let folds = self.inner.folds();
    let at = if fold < 0 {
      fold.checked_add_unsigned(folds.len())
    } else {
      Some(fold)
    }
    .and_then(|at| usize::try_from(at).ok())
    .filter(|&at| at < folds.len())
    .ok_or_else(|| PyIndexError::new_err(crate::error::out_of_range("fold", fold, folds.len())))?;

    plain(py, &folds[at]).map(Typed::new)
  }

  /// Iterates the folds' records, in order.
  ///
  /// Returns:
  ///     An iterator over `splits.folds`.
  fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, FoldIteratorHint>> {
    Ok(Typed::new(plain(py, &self.inner.folds())?.try_iter()?.into_any()))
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

  /// The spec: protocol, unit kind and seed.
  #[getter]
  fn spec<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, SplitSpecHint>> {
    plain(py, self.inner.spec()).map(Typed::new)
  }

  /// The folds, in order: who is held out and validates, counts per role, exclusions, overlaps.
  #[getter]
  fn folds<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, FoldsHint>> {
    plain(py, &self.inner.folds()).map(Typed::new)
  }

  /// The folds the protocol asks for that could not be built, with why.
  #[getter]
  fn skipped<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, SkippedFoldsHint>> {
    plain(py, &self.inner.skipped()).map(Typed::new)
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
  fn members<'py>(&self, py: Python<'py>, fold: usize, role: Choice<Role>) -> PyResult<NdArray<'py, u32>> {
    let (Choice(role), splits) = (role, Arc::clone(&self.inner));
    let members = py.detach(move || splits.members(fold));

    array(py, &members, |members| Ok(members.role(role)), &[])
  }
}
