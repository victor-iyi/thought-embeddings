//! [`PyNan`] (`Nan`): where a stream's samples are NaN.
//!
//! # Examples
//!
//! Shown in use by `tests/view/test_ergonomics.py::test_every_view_class_has_a_repr_naming_what_it_is`.

use std::sync::Arc;

use pyo3::prelude::*;
use the::store::Outcome;
use the::view::Nan;

use super::short;
use crate::choice::Choice;
use crate::convert::{plain, repr};
use crate::view::array::{NdArray, table};
use crate::view::{NanReportsHint, Typed};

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

impl From<Nan> for PyNan {
  /// The Python class of a nan view just built.
  ///
  /// # Examples
  ///
  /// Shown through `View.nan`, which returns the view it built as this class.
  fn from(nan: Nan) -> Self {
    Self { inner: Arc::new(nan) }
  }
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
      repr(py, self.inner.outcome().name())?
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
  fn outcome(&self) -> Choice<Outcome> {
    Choice(self.inner.outcome())
  }

  /// Every run, `(runs, len(RUN_COLUMNS))` int64: recording, part, first element, length in elements.
  #[getter]
  fn runs<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, i64>> {
    table(py, &self.inner, Nan::runs)
  }

  /// Each recording's report: whether it has the stream, its elements and NaN count, its runs.
  #[getter]
  fn reports<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, NanReportsHint>> {
    plain(py, &self.inner.reports()).map(Typed::new)
  }
}
