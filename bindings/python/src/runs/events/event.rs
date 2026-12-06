//! [`PyEvent`] (`Event`): one event of a run's log.
//!
//! # Examples
//!
//! Shown in use by `tests/runs/test_runs.py::test_events_read_in_order_and_filtered_by_kind`.

use std::sync::Arc;

use pyo3::prelude::*;

use super::read::Read;
use crate::convert::{self, plain};
use crate::view::{JsonObjectHint, Typed};

/// One event of a run's log: its sequence number, time, units and kind, and the line as the journal holds it.
///
/// Example:
///     >>> event = next(iter(run.events()))
///     >>> event.kind, event.seq
///     ('open', 0)
#[pyclass(name = "Event", module = "thought_embeddings.runs", frozen)]
pub(crate) struct PyEvent {
  /// The event.
  pub(super) inner: Arc<Read>,
}

#[pymethods]
impl PyEvent {
  /// The sequence number: dense from 0 per run, across attempts and segments.
  #[getter]
  fn seq(&self) -> u64 {
    self.inner.seq
  }

  /// When it was written, in Unix seconds.
  #[getter]
  fn t(&self) -> f64 {
    self.inner.t
  }

  /// The units done when it was written.
  #[getter]
  fn u(&self) -> u64 {
    self.inner.u
  }

  /// The kind, by its name in `EVENT_KINDS`.
  #[getter]
  fn kind(&self) -> &'static str {
    self.inner.kind
  }

  /// The attempt that wrote it; 0 when nothing says.
  #[getter]
  fn attempt(&self) -> u32 {
    self.inner.attempt
  }

  /// Whether a later attempt did its work again: drawn as a ghost, never as the curve.
  #[getter]
  fn lost(&self) -> bool {
    self.inner.lost
  }

  /// Where it was read: a segment's or the record's key, or `journal` for the live stretch.
  #[getter]
  fn source(&self) -> String {
    self.inner.source.clone()
  }

  /// The line as the journal holds it, `k`, `seq`, `t` and `u` included; a score's card is Verdict's JSON.
  #[getter]
  fn data<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, JsonObjectHint>> {
    Ok(Typed::new(plain(py, &self.inner.data)?))
  }

  /// The event as Python would spell a summary of it.
  ///
  /// Returns:
  ///     The text.
  ///
  /// Example:
  ///     >>> event
  ///     Event(seq=0, kind='open', u=0, attempt=1, lost=False)
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "Event(seq={}, kind={}, u={}, attempt={}, lost={})",
      self.inner.seq,
      convert::repr(py, self.inner.kind)?,
      self.inner.u,
      self.inner.attempt,
      convert::repr(py, self.inner.lost)?
    ))
  }
}
