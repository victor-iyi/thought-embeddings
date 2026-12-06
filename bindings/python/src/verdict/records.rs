//! The records a scoring returns, as frozen Python classes: [`PyInterval`], [`PyMetric`] with its [`PyBasis`] and
//! [`PyFloorOutcome`]s.
//!
//! Each wraps the Rust record, so its text is the library's own: a metric prints its value, interval, chance level,
//! binomial tail, basis and every floor, and there is no way to ask for the number alone as text.

use pyo3::prelude::*;
use the::store::Closed;
use the::verdict::{
  Basis, FitBasis, FloorOutcome, GalleryName, Interval, Metric, ModelFit, Positives, Presentation, Queries, Summary,
};

use super::record::{record, shown};
use super::{floor_name, metric_name};
use crate::choice::Choice;

/// What was fitted before a scoring, by the tag its basis stores: `none`, `train_split` or `enrollment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(rename_all = "snake_case", kind = "fit")]
pub(crate) enum FitKind {
  /// Nothing.
  None,
  /// A transform fitted on the training split.
  TrainSplit,
  /// A transform fitted on the held-out subject's own epochs.
  Enrollment,
}

impl FitKind {
  /// The kind of `fit`.
  const fn of(fit: &FitBasis) -> Self {
    match fit {
      FitBasis::None => Self::None,
      FitBasis::TrainSplit { .. } => Self::TrainSplit,
      FitBasis::Enrollment { .. } => Self::Enrollment,
    }
  }
}

/// What the caller declared a model was trained on, by the tag its basis stores: `undeclared` or `declared`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(rename_all = "snake_case", kind = "model fit")]
pub(crate) enum ModelFitKind {
  /// Nothing was declared.
  Undeclared,
  /// The training subjects were named.
  Declared,
}

impl ModelFitKind {
  /// The kind of `model`.
  const fn of(model: &ModelFit) -> Self {
    match model {
      ModelFit::Undeclared => Self::Undeclared,
      ModelFit::Declared { .. } => Self::Declared,
    }
  }
}

/// What the presentation order of a reader gallery's queries lets a number mean, by the tag its basis stores:
/// `unrecorded`, `stimulus_and_position_locked` or `partial`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(rename_all = "snake_case", kind = "presentation order")]
pub(crate) enum PresentationOrder {
  /// The source records no presentation order.
  Unrecorded,
  /// Every scored query meets a positive, and no other candidate, at its own presentation place.
  StimulusAndPositionLocked,
  /// Some scored queries, perhaps none, are position-locked.
  Partial,
}

impl PresentationOrder {
  /// The tag of `presentation`.
  const fn of(presentation: Presentation) -> Self {
    match presentation {
      Presentation::Unrecorded => Self::Unrecorded,
      Presentation::Locked { .. } => Self::StimulusAndPositionLocked,
      Presentation::Partial { .. } => Self::Partial,
    }
  }
}

record! {
  /// A confidence interval, as `[low, high]` at `level`.
  ///
  /// Example:
  ///     >>> verdict.bootstrap([0.0, 1.0, 1.0, 0.0, 1.0], seed=1).level
  ///     0.95
  PyInterval("Interval") wraps Interval as super::IntervalHint, text = shown::<Interval>;

  /// The lower bound.
  #[getter]
  fn low(&self) -> f64 {
    self.inner.low
  }

  /// The upper bound.
  #[getter]
  fn high(&self) -> f64 {
    self.inner.high
  }

  /// The coverage, such as 0.95.
  #[getter]
  fn level(&self) -> f64 {
    self.inner.level
  }

  /// Whether the whole interval lies above `x`.
  ///
  /// Args:
  ///     x: The value to compare with.
  ///
  /// Returns:
  ///     True when the lower bound exceeds `x`.
  fn above(&self, x: f64) -> bool {
    self.inner.above(x)
  }

  /// Whether `x` lies inside the interval, bounds included.
  fn __contains__(&self, x: f64) -> bool {
    (self.inner.low..=self.inner.high).contains(&x)
  }
}

/// A queries record's text: how many were offered, scored, excluded and unlabelled.
fn queries_text(queries: &Queries) -> String {
  let outside = if queries.outside_vocabulary > 0 {
    format!(", outside_vocabulary={}", queries.outside_vocabulary)
  } else {
    String::new()
  };

  format!(
    "Queries(total={}, scored={}, excluded_no_positive={}, unlabelled={}, non_finite={}{outside})",
    queries.total, queries.scored, queries.excluded_no_positive, queries.unlabelled, queries.non_finite
  )
}

record! {
  /// How many queries a scoring was offered and what became of them.
  ///
  /// A query with no positive among its candidates is excluded and counted, never scored zero.
  PyQueries("Queries") wraps Queries as super::QueriesHint, text = queries_text;

  /// The labelled queries offered.
  #[getter]
  fn total(&self) -> usize {
    self.inner.total
  }

  /// The queries scored: the denominator of every pooled value.
  #[getter]
  fn scored(&self) -> usize {
    self.inner.scored
  }

  /// The labelled queries left out for having no positive (or too few candidates).
  #[getter]
  fn excluded_no_positive(&self) -> usize {
    self.inner.excluded_no_positive
  }

  /// The offered rows left out for having no stimulus.
  #[getter]
  fn unlabelled(&self) -> usize {
    self.inner.unlabelled
  }

  /// The queries dropped, on request (`drop_non_finite=True`), for a vector that was NaN or infinite.
  #[getter]
  fn non_finite(&self) -> usize {
    self.inner.non_finite
  }

  /// The labelled queries whose word is outside a vocabulary gallery's words.
  ///
  /// They are never scored, so a number on the gallery speaks only for the rest; 0 on any other gallery.
  #[getter]
  fn outside_vocabulary(&self) -> usize {
    self.inner.outside_vocabulary
  }
}

record! {
  /// The mean, median and range of a count, such as the candidates per query.
  PySummary("Summary") wraps Summary as super::SummaryHint, text = shown::<Summary>;

  /// The mean.
  #[getter]
  fn mean(&self) -> f64 {
    self.inner.mean
  }

  /// The median.
  #[getter]
  fn median(&self) -> f64 {
    self.inner.median
  }

  /// The smallest value.
  #[getter]
  fn min(&self) -> f64 {
    self.inner.min
  }

  /// The largest value.
  #[getter]
  fn max(&self) -> f64 {
    self.inner.max
  }
}

record! {
  /// What a number was measured on: dataset, gallery, positives, denominator, candidates and fit.
  ///
  /// Two metrics are comparable only on the same basis; `gallery_key` digests everything the gallery ranks.
  PyBasis("Basis") wraps Basis as super::BasisHint, text = shown::<Basis>;

  /// The dataset or archive the readings came from.
  #[getter]
  fn dataset(&self) -> String {
    self.inner.dataset.clone()
  }

  /// The gallery kind: `'cross-reader'`, `'cross-reader-band'`, `'text'` or `'text-band'`.
  #[getter]
  fn gallery(&self) -> Choice<GalleryName> {
    Choice(self.inner.gallery.name().0)
  }

  /// The gallery's length band in words, or None when it has none.
  #[getter]
  fn tol(&self) -> Option<u32> {
    self.inner.gallery.name().1
  }

  /// A digest of the gallery's spec and every query and candidate, as hex.
  #[getter]
  fn gallery_key(&self) -> String {
    self.inner.gallery_key.to_hex()
  }

  /// What counts as a hit: `'one_text'` or `'other_readers'`.
  #[getter]
  fn positives(&self) -> Choice<Positives> {
    Choice(self.inner.positives)
  }

  /// The queries offered, scored and excluded.
  #[getter]
  fn queries(&self) -> PyQueries {
    PyQueries::new(self.inner.queries)
  }

  /// The number of scored queries every pooled value divides by.
  #[getter]
  fn denominator(&self) -> usize {
    self.inner.denominator
  }

  /// The candidates each scored query was ranked against.
  #[getter]
  fn candidates(&self) -> PySummary {
    PySummary::new(self.inner.candidates)
  }

  /// What was fitted before scoring: `'none'`, `'train_split'` or `'enrollment'`.
  #[getter]
  fn fit(&self) -> Choice<FitKind> {
    Choice(FitKind::of(&self.inner.fit))
  }

  /// What the caller declared the model was trained on: `'declared'` or `'undeclared'`.
  #[getter]
  fn model_fit(&self) -> Choice<ModelFitKind> {
    Choice(ModelFitKind::of(&self.inner.model))
  }

  /// The subjects the model was declared to be trained on, or None when undeclared.
  #[getter]
  fn trained_on(&self) -> Option<Vec<String>> {
    match &self.inner.model {
      ModelFit::Undeclared => None,
      ModelFit::Declared { trained_on } => Some(trained_on.clone()),
    }
  }

  /// The candidates dropped, on request (`drop_non_finite=True`), for a vector that was NaN or infinite.
  #[getter]
  fn non_finite_candidates(&self) -> usize {
    self.inner.non_finite_candidates
  }

  /// What the presentation order lets the number mean; None on a text gallery, never presented in an order.
  ///
  /// It is `'unrecorded'` when the source records no order, `'partial'` when not every query is position-locked,
  /// and `'stimulus_and_position_locked'` when every scored query met a positive, and no other candidate, at its own
  /// presentation place (task and position), so presentation position alone ranks a positive first; set the
  /// positions with `Readings.with_positions`.
  ///
  /// Example:
  ///     >>> import numpy
  ///     >>> readings = verdict.Readings.from_names(
  ///     ...     subject=['A', 'A', 'B', 'B'], stimulus=[1, 2, 1, 2], length=[3, 4, 3, 4]
  ///     ... ).with_positions([0, 1, 0, 1])
  ///     >>> embeddings = verdict.Embeddings(numpy.eye(2, dtype=numpy.float32)[[0, 1, 0, 1]], readings, name='toy')
  ///     >>> basis = verdict.score(embeddings, trained_on='undeclared', holdout='A', resamples=50).top1.basis
  ///     >>> basis.presentation, basis.position_locked
  ///     ('stimulus_and_position_locked', 2)
  #[getter]
  fn presentation(&self) -> Option<Choice<PresentationOrder>> {
    self.inner.presentation.map(|presentation| Choice(PresentationOrder::of(presentation)))
  }

  /// How many scored queries are position-locked; None when no order is recorded, or on a text gallery.
  ///
  /// Example:
  ///     >>> import numpy
  ///     >>> readings = verdict.Readings.from_names(subject=['A', 'B'], stimulus=[1, 1])
  ///     >>> embeddings = verdict.Embeddings(numpy.ones((2, 2), dtype=numpy.float32), readings, name='toy')
  ///     >>> card = verdict.score(embeddings, trained_on='undeclared', holdout='A', resamples=50)
  ///     >>> card.top1.basis.presentation, card.top1.basis.position_locked is None
  ///     ('unrecorded', True)
  #[getter]
  fn position_locked(&self) -> Option<usize> {
    match self.inner.presentation? {
      Presentation::Unrecorded => None,
      Presentation::Locked { queries } => Some(queries),
      Presentation::Partial { locked, .. } => Some(locked),
    }
  }

  /// How many readings the fit saw, or None when nothing was fitted.
  #[getter]
  fn fit_rows(&self) -> Option<usize> {
    match self.inner.fit {
      FitBasis::None => None,
      FitBasis::TrainSplit { rows } => Some(rows),
      FitBasis::Enrollment { calibration } => Some(calibration),
    }
  }
}

record! {
  /// A brain-free floor scored on the same gallery as a metric.
  ///
  /// It carries its own value, the paired difference to the score and whether the score clears it.
  ///
  /// A score clears a floor when the paired bootstrap interval of the per-query difference lies above 0.
  PyFloorOutcome("FloorOutcome") wraps FloorOutcome as super::FloorOutcomeHint, text = shown::<FloorOutcome>;

  /// The floor's name, such as `'length:1'` or `'signature:total'`.
  #[getter]
  fn floor(&self) -> String {
    floor_name(&self.inner.floor)
  }

  /// The floor's own value of the metric.
  #[getter]
  fn value(&self) -> f64 {
    self.inner.value
  }

  /// The paired interval of score minus floor over the same queries.
  #[getter]
  fn difference(&self) -> PyInterval {
    PyInterval::new(self.inner.difference)
  }

  /// Whether the score clears the floor.
  #[getter]
  fn cleared(&self) -> bool {
    self.inner.cleared
  }
}

record! {
  /// A metric with everything that makes it a claim: interval, chance, binomial tail, basis and floors.
  ///
  /// `repr` and `str` print all of it together; `value` is there for code that compares, and never stands alone in
  /// text.
  ///
  /// Example:
  ///     >>> 'chance' in str(card['top-1'])
  ///     True
  PyMetric("Metric") wraps Metric as super::MetricHint, text = shown::<Metric>;

  /// The metric's name: `'top-1'`, `'top-5'`, `'top-10'`, `'mrr'` or `'rank_percentile'`.
  #[getter]
  fn name(&self) -> String {
    metric_name(self.inner.name)
  }

  /// The cut-off of a top-K metric, or None for the others.
  #[getter]
  fn k(&self) -> Option<u32> {
    match self.inner.name {
      the::verdict::MetricName::Top(k) => Some(k),
      _ => None,
    }
  }

  /// The metric pooled over the scored queries.
  #[getter]
  fn value(&self) -> f64 {
    self.inner.value
  }

  /// The bootstrap interval of the value.
  #[getter]
  fn ci(&self) -> PyInterval {
    PyInterval::new(self.inner.ci)
  }

  /// The value a random ranking gets on the same queries.
  #[getter]
  fn chance(&self) -> f64 {
    self.inner.chance
  }

  /// The exact binomial upper tail of a top-K value against its chance level, or None for the other metrics.
  #[getter]
  fn p(&self) -> Option<f64> {
    self.inner.p
  }

  /// What the number was measured on.
  #[getter]
  fn basis(&self) -> PyBasis {
    PyBasis::new(self.inner.basis.clone())
  }

  /// Every floor scored on the same basis, cleared or not.
  #[getter]
  fn floors(&self) -> Vec<PyFloorOutcome> {
    self.inner.floors.iter().cloned().map(PyFloorOutcome::new).collect()
  }

  /// The floors the value clears.
  #[getter]
  fn cleared(&self) -> Vec<PyFloorOutcome> {
    self.inner.cleared().cloned().map(PyFloorOutcome::new).collect()
  }

  /// The value minus its chance level.
  #[getter]
  fn lift(&self) -> f64 {
    self.inner.lift()
  }
}
