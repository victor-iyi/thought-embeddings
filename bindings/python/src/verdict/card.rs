//! [`PyScorecard`], the metrics of one scoring, and [`PyLoso`], the scorecards of a leave-one-subject-out sweep.

use std::sync::Arc;

use pyo3::exceptions::{PyIndexError, PyKeyError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyList;
use the::verdict::{LosoSummary, MetricName, Scorecard};

use super::record::{dict, json};
use super::records::PyMetric;
use super::spreads::PyLosoSummary;
use super::{LosoHint, ScorecardHint};
use super::{metric_name, parse_metric};
use crate::convert::quoted;
use crate::view::{NdArray, Typed, array};

/// The metrics of one scoring on one gallery, each with its floors, and the per-query values behind them.
///
/// Printing it prints every metric with its interval, chance level, binomial tail, basis and floors. It is immutable.
///
/// Example:
///     >>> card = verdict.score(embeddings, trained_on='undeclared', holdout='ZAB')
///     >>> card['top-1'].basis.queries.scored > 0
///     True
#[pyclass(name = "Scorecard", module = "thought_embeddings.verdict", frozen, eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyScorecard {
  /// The Rust scorecard.
  pub(crate) inner: Arc<Scorecard>,
}

impl PyScorecard {
  /// The metric called `name`, or the `KeyError` Python raises for it.
  fn metric(&self, name: &str) -> PyResult<PyMetric> {
    parse_metric(name)
      .and_then(|name| self.inner.metric(name))
      .cloned()
      .map(PyMetric::new)
      .ok_or_else(|| {
        let names: Vec<String> = self
          .inner
          .metrics
          .iter()
          .map(|metric| metric_name(metric.name))
          .collect();

        PyKeyError::new_err(format!(
          "no metric {}; this scorecard holds {}",
          quoted(name),
          names.join(", ")
        ))
      })
  }

  /// A fixed metric by name; every scorecard holds the five, so a miss is a `KeyError` all the same.
  fn named(&self, name: MetricName) -> PyResult<PyMetric> {
    self.metric(&metric_name(name))
  }
}

#[pymethods]
impl PyScorecard {
  /// Every metric, in order: top-1, top-5, top-10, MRR, rank percentile.
  #[getter]
  fn metrics(&self) -> Vec<PyMetric> {
    self.inner.metrics.iter().cloned().map(PyMetric::new).collect()
  }

  /// The top-1 metric.
  #[getter]
  fn top1(&self) -> PyResult<PyMetric> {
    self.named(MetricName::Top(1))
  }

  /// The top-5 metric.
  #[getter]
  fn top5(&self) -> PyResult<PyMetric> {
    self.named(MetricName::Top(5))
  }

  /// The top-10 metric.
  #[getter]
  fn top10(&self) -> PyResult<PyMetric> {
    self.named(MetricName::Top(10))
  }

  /// The mean reciprocal rank.
  #[getter]
  fn mrr(&self) -> PyResult<PyMetric> {
    self.named(MetricName::Mrr)
  }

  /// The rank percentile.
  #[getter]
  fn rank_percentile(&self) -> PyResult<PyMetric> {
    self.named(MetricName::RankPercentile)
  }

  /// The scored queries' reading rows, in query order, as a read-only array of `uint32`.
  #[getter]
  fn query_rows<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, u32>> {
    array(py, &self.inner, |card| Ok(card.per_query.rows.as_slice()), &[])
  }

  /// Each scored query's rank percentile, as a read-only array of `float64`.
  #[getter]
  fn query_rank_percentile<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, f64>> {
    array(
      py,
      &self.inner,
      |card| Ok(card.per_query.rank_percentile.as_slice()),
      &[],
    )
  }

  /// Each scored query's reciprocal rank, as a read-only array of `float64`.
  #[getter]
  fn query_reciprocal<'py>(&self, py: Python<'py>) -> PyResult<NdArray<'py, f64>> {
    array(py, &self.inner, |card| Ok(card.per_query.reciprocal.as_slice()), &[])
  }

  /// Each scored query's probability of a hit within the top `k`, as a read-only array of `float64`.
  ///
  /// Args:
  ///     k: A cut-off the scorecard holds: 1, 5 or 10.
  ///
  /// Returns:
  ///     One value per scored query, in query order.
  ///
  /// Raises:
  ///     KeyError: The scorecard has no such cut-off.
  fn query_hits<'py>(&self, py: Python<'py>, k: u32) -> PyResult<NdArray<'py, f64>> {
    let at = self
      .inner
      .per_query
      .ks
      .iter()
      .position(|&known| known == k)
      .ok_or_else(|| {
        PyKeyError::new_err(format!(
          "no cut-off k={k}; this scorecard holds k = {}",
          self
            .inner
            .per_query
            .ks
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(", ")
        ))
      })?;

    array(
      py,
      &self.inner,
      move |card| Ok(card.per_query.hit_at[at].as_slice()),
      &[],
    )
  }

  /// The number of metrics.
  fn __len__(&self) -> usize {
    self.inner.metrics.len()
  }

  /// A metric by name.
  ///
  /// Args:
  ///     name: `'top-1'`, `'top-5'`, `'top-10'`, `'mrr'` or `'rank_percentile'`.
  ///
  /// Raises:
  ///     KeyError: The scorecard holds no such metric.
  fn __getitem__(&self, name: &str) -> PyResult<PyMetric> {
    self.metric(name)
  }

  /// Whether the scorecard holds a metric of this name.
  fn __contains__(&self, name: &str) -> bool {
    parse_metric(name).is_some_and(|name| self.inner.metric(name).is_some())
  }

  /// Iterates the metrics, in order.
  fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyIterator>> {
    PyList::new(py, self.metrics())?.try_iter()
  }

  /// Every metric as text, each with its interval, chance, binomial tail, basis and floors.
  fn __repr__(&self) -> String {
    self.inner.to_string()
  }

  /// The same text as `repr`.
  fn __str__(&self) -> String {
    self.__repr__()
  }

  /// The scorecard as plain Python objects: every metric with its basis and floors, and the per-query values.
  ///
  /// Returns:
  ///     The fields; a number that is not finite is None.
  ///
  /// Example:
  ///     >>> record = verdict.score(embeddings, trained_on='undeclared', holdout='ZAB').to_dict()
  ///     >>> sorted(record), record['metrics'][0]['name']
  ///     (['bits', 'metrics', 'per_query'], {'k': 1, 'metric': 'top'})
  fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, ScorecardHint>> {
    dict(py, &*self.inner)
  }

  /// The scorecard as JSON.
  ///
  /// Args:
  ///     indent: Spaces per level, or None for one compact line.
  ///
  /// Returns:
  ///     The JSON text; a number that is not finite is null.
  #[pyo3(signature = (*, indent = None))]
  fn to_json(&self, indent: Option<usize>) -> PyResult<String> {
    json(&*self.inner, indent)
  }

  /// The scorecard as HTML for a notebook: every metric as the dashboard's score bar.
  ///
  /// The bars are drawn by the dashboard's own component, with its refusals; the printed card is there for a viewer
  /// that runs no script.
  ///
  /// Returns:
  ///     The HTML.
  #[pyo3(name = "_repr_html_")]
  fn repr_html(&self) -> String {
    crate::dash::html::scorecard(&self.inner)
  }
}

/// A leave-one-subject-out sweep: one scorecard per held-out subject and their summary.
///
/// Indexing by subject gives that fold's scorecard; `summary` is the spread over folds.
///
/// Example:
///     >>> sweep = verdict.loso(embeddings, trained_on='undeclared')
///     >>> sorted(sweep.subjects) == sorted(embeddings.readings.subjects)
///     True
#[pyclass(name = "Loso", module = "thought_embeddings.verdict", frozen, eq)]
#[derive(Clone, PartialEq)]
pub(crate) struct PyLoso {
  /// Each fold's held-out subject and its scorecard, in subject order.
  pub(crate) folds: Vec<(String, Arc<Scorecard>)>,
  /// The folds summarised.
  pub(crate) summary: LosoSummary,
}

#[pymethods]
impl PyLoso {
  /// The held-out subjects, in fold order.
  #[getter]
  fn subjects(&self) -> Vec<String> {
    self.folds.iter().map(|(subject, _)| subject.clone()).collect()
  }

  /// Each fold's scorecard, in fold order.
  #[getter]
  fn folds(&self) -> Vec<PyScorecard> {
    self
      .folds
      .iter()
      .map(|(_, card)| PyScorecard {
        inner: Arc::clone(card),
      })
      .collect()
  }

  /// The folds summarised: each metric's spread and how many folds beat chance.
  #[getter]
  fn summary(&self) -> PyLosoSummary {
    PyLosoSummary::new(self.summary.clone())
  }

  /// The number of folds.
  fn __len__(&self) -> usize {
    self.folds.len()
  }

  /// A fold's scorecard, by held-out subject name or by fold position (negative counts from the end).
  ///
  /// Args:
  ///     fold: The subject's name, or the fold's index.
  ///
  /// Raises:
  ///     KeyError: No fold holds out this subject.
  ///     IndexError: The position is past the first or last fold.
  ///     TypeError: The key is neither a name nor an integer.
  fn __getitem__(&self, fold: &Bound<'_, PyAny>) -> PyResult<PyScorecard> {
    let card = |position: usize| PyScorecard {
      inner: Arc::clone(&self.folds[position].1),
    };

    if let Ok(position) = fold.extract::<isize>() {
      let count = self.folds.len();
      let at = if position < 0 {
        count.checked_sub(position.unsigned_abs())
      } else {
        Some(position.unsigned_abs()).filter(|&at| at < count)
      };

      return at
        .map(card)
        .ok_or_else(|| PyIndexError::new_err(crate::error::out_of_range("fold", position, count)));
    }

    let name: String = fold.extract().map_err(|_| {
      PyTypeError::new_err(format!(
        "a fold is found by subject name or position, not {}",
        fold
          .get_type()
          .name()
          .map_or_else(|_| "this".to_owned(), |name| name.to_string())
      ))
    })?;

    self
      .folds
      .iter()
      .position(|(subject, _)| *subject == name)
      .map(card)
      .ok_or_else(|| {
        let subjects: Vec<&str> = self.folds.iter().map(|(subject, _)| subject.as_str()).collect();

        PyKeyError::new_err(format!(
          "no fold holds out {}; the folds hold out {}",
          quoted(&name),
          subjects.join(", ")
        ))
      })
  }

  /// The summary, with the held-out subjects, as text.
  fn __repr__(&self) -> String {
    let held: Vec<&str> = self.folds.iter().map(|(subject, _)| subject.as_str()).collect();

    format!("Loso over {}\n{}", held.join(", "), self.summary)
  }

  /// The same text as `repr`.
  fn __str__(&self) -> String {
    self.__repr__()
  }

  /// The sweep as plain Python objects: each fold's scorecard by subject, and the summary.
  ///
  /// Returns:
  ///     The fields; a number that is not finite is None.
  ///
  /// Example:
  ///     >>> record = verdict.loso(embeddings, trained_on='undeclared').to_dict()
  ///     >>> sorted(record), sorted(record['folds'][0])
  ///     (['folds', 'summary'], ['scorecard', 'subject'])
  fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Typed<'py, LosoHint>> {
    dict(py, &self.document())
  }

  /// The sweep as JSON.
  ///
  /// Args:
  ///     indent: Spaces per level, or None for one compact line.
  ///
  /// Returns:
  ///     The JSON text; a number that is not finite is null.
  #[pyo3(signature = (*, indent = None))]
  fn to_json(&self, indent: Option<usize>) -> PyResult<String> {
    json(&self.document(), indent)
  }
}

impl PyLoso {
  /// The serialisable form: `{"folds": [{"subject", "scorecard"}], "summary"}`.
  fn document(&self) -> serde_json::Value {
    let folds: Vec<serde_json::Value> = self
      .folds
      .iter()
      .map(|(subject, card)| serde_json::json!({ "subject": subject, "scorecard": &**card }))
      .collect();

    serde_json::json!({ "folds": folds, "summary": &self.summary })
  }
}
