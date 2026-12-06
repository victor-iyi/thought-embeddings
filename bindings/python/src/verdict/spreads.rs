//! The leave-one-subject-out records: [`PySpread`] of one metric and [`PyLosoSummary`] of a whole sweep.

use pyo3::prelude::*;
use the::verdict::{LosoSummary, Spread};

use super::metric_name;
use super::record::{record, shown};
use crate::convert::quoted;

record! {
  /// One metric's values over the folds of a leave-one-subject-out sweep.
  PySpread("Spread") wraps Spread as super::SpreadHint, text = shown::<Spread>;

  /// The metric's name, as `Metric.name` spells it.
  #[getter]
  fn name(&self) -> String {
    metric_name(self.inner.name)
  }

  /// The folds with a value.
  #[getter]
  fn folds(&self) -> usize {
    self.inner.folds
  }

  /// The mean over folds.
  #[getter]
  fn mean(&self) -> f64 {
    self.inner.mean
  }

  /// The standard deviation over folds (n - 1), NaN with fewer than two.
  #[getter]
  fn sd(&self) -> f64 {
    self.inner.sd
  }

  /// The smallest fold value.
  #[getter]
  fn min(&self) -> f64 {
    self.inner.min
  }

  /// The largest fold value.
  #[getter]
  fn max(&self) -> f64 {
    self.inner.max
  }

  /// The mean chance level over folds.
  #[getter]
  fn chance(&self) -> f64 {
    self.inner.chance
  }
}

record! {
  /// A leave-one-subject-out sweep summarised: each metric's spread and how many folds beat chance.
  PyLosoSummary("LosoSummary") wraps LosoSummary as super::LosoSummaryHint, text = shown::<LosoSummary>;

  /// The number of folds.
  #[getter]
  fn folds(&self) -> usize {
    self.inner.folds
  }

  /// Each metric's mean, deviation, range and chance level over the folds.
  #[getter]
  fn spreads(&self) -> Vec<PySpread> {
    self.inner.spreads.iter().copied().map(PySpread::new).collect()
  }

  /// The folds whose top-1 binomial p is below 0.05.
  #[getter]
  fn top1_significant(&self) -> usize {
    self.inner.top1_significant
  }

  /// The folds whose top-1 is above its chance level.
  #[getter]
  fn top1_above_chance(&self) -> usize {
    self.inner.top1_above_chance
  }

  /// One metric's spread.
  ///
  /// Args:
  ///     name: The metric, such as `'top-1'`.
  ///
  /// Returns:
  ///     Its spread over the folds.
  ///
  /// Raises:
  ///     KeyError: The sweep holds no such metric.
  fn spread(&self, name: &str) -> PyResult<PySpread> {
    self
      .inner
      .spreads
      .iter()
      .find(|spread| metric_name(spread.name) == name)
      .copied()
      .map(PySpread::new)
      .ok_or_else(|| {
        let names: Vec<String> = self.inner.spreads.iter().map(|spread| metric_name(spread.name)).collect();

        pyo3::exceptions::PyKeyError::new_err(format!(
          "no spread for the metric {}; this sweep holds {}",
          quoted(name),
          names.join(", ")
        ))
      })
  }
}
