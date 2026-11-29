//! [`PySummary`]: a plan's summary per (arm, seed), with the cells the summary could not score.

use std::collections::BTreeMap;

use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use serde_json::Value;

use crate::convert::plain;
use crate::convert::quoted;
use crate::verdict::PyLoso;
use crate::view::{Typed, record_hint};

record_hint!(UnscoredHint, UnscoredsHint, "thought_embeddings.runs", "UnscoredRecord");

/// One (arm, seed) of a plan.
pub(crate) type Group = (String, u64);

/// Verdict's held-out summary of a plan, one `verdict.Loso` per arm and seed, and the cells it left out.
///
/// It reads as a read-only mapping from `(arm, seed)` to `Loso`. An (arm, seed) none of whose runs has a card on the
/// gallery has no `Loso`; its cells are in `unscored` with the reason each has no card, so nothing is dropped silently.
///
/// Example:
///     >>> summary = runs.summary(store, plan.key, label='text')
///     >>> sorted(summary), summary.unscored
///     ([('base', 1)], [])
#[pyclass(name = "Summary", module = "thought_embeddings.runs", frozen)]
pub(crate) struct PySummary {
  /// The scored groups.
  groups: BTreeMap<Group, PyLoso>,
  /// Each cell without a card, as a record.
  unscored: Vec<Value>,
}

impl PySummary {
  /// A summary of `groups` that left `unscored` out.
  pub(crate) fn new(groups: BTreeMap<Group, PyLoso>, unscored: Vec<Value>) -> Self {
    Self { groups, unscored }
  }
}

#[pymethods]
impl PySummary {
  /// The cells the summary could not score, one record each: `arm`, `seed`, `held_out`, `reason` and `kind`.
  ///
  /// `kind` is `no_report` (the run is not finished, or not evaluated yet), `report_absent` or `no_card`. Empty when
  /// every cell of the plan is scored.
  ///
  /// Returns:
  ///     The records, in (arm, seed) order.
  #[getter]
  fn unscored<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, UnscoredsHint>> {
    Ok(Typed::new(plain(py, &self.unscored)?))
  }

  /// Whether every cell of the plan is in the summary.
  ///
  /// Returns:
  ///     True when `unscored` is empty.
  #[getter]
  fn complete(&self) -> bool {
    self.unscored.is_empty()
  }

  /// The `(arm, seed)` pairs that have a summary, in order.
  ///
  /// Returns:
  ///     The pairs.
  fn keys(&self) -> Vec<Group> {
    self.groups.keys().cloned().collect()
  }

  /// The sweeps, in the order of `keys`.
  ///
  /// Returns:
  ///     The sweeps.
  fn values(&self) -> Vec<PyLoso> {
    self.groups.values().cloned().collect()
  }

  /// Each `(arm, seed)` with its sweep.
  ///
  /// Returns:
  ///     The pairs.
  fn items(&self) -> Vec<(Group, PyLoso)> {
    self
      .groups
      .iter()
      .map(|(group, loso)| (group.clone(), loso.clone()))
      .collect()
  }

  /// The number of (arm, seed) pairs with a summary.
  fn __len__(&self) -> usize {
    self.groups.len()
  }

  /// Whether `(arm, seed)` has a summary.
  fn __contains__(&self, group: &Bound<'_, PyAny>) -> bool {
    group
      .extract::<Group>()
      .is_ok_and(|group| self.groups.contains_key(&group))
  }

  /// The sweep of one `(arm, seed)`.
  ///
  /// Raises:
  ///     KeyError: That pair has no summary; `unscored` says which of its cells lack a card.
  fn __getitem__(&self, group: &Bound<'_, PyAny>) -> PyResult<PyLoso> {
    let group: Group = group.extract()?;

    self.groups.get(&group).cloned().ok_or_else(|| {
      PyKeyError::new_err(format!(
        "no summary for arm {} seed {}: that pair scored no fold; {} cells are unscored, and `unscored` lists them",
        quoted(&group.0),
        group.1,
        self.unscored.len()
      ))
    })
  }

  /// The `(arm, seed)` pairs that have a summary, in order.
  fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
    PyList::new(py, self.keys())?.try_iter()
  }

  /// The summary as text: how many pairs are scored and how many cells are not.
  fn __repr__(&self) -> String {
    format!(
      "Summary({} scored, {} cells unscored)",
      self.groups.len(),
      self.unscored.len()
    )
  }
}
