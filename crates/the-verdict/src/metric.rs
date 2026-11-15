//! [`Metric`]: a value that never travels without its interval, its chance level, its basis and its floors.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::stats::as_f64;
use crate::{FitBasis, FloorSpec, GallerySpec, Interval, ModelFit, Positives};

/// Which retrieval metric.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "metric", content = "k", rename_all = "snake_case")]
pub enum MetricName {
  /// The probability that the first positive is within the top K.
  Top(u32),
  /// The mean reciprocal rank of the first positive.
  Mrr,
  /// The mean rank percentile of the first positive (1 first, 0 last).
  RankPercentile,
}

impl fmt::Display for MetricName {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Top(k) => write!(f, "top-{k}"),
      Self::Mrr => f.write_str("MRR"),
      Self::RankPercentile => f.write_str("rank percentile"),
    }
  }
}

/// A distribution in four numbers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Summary {
  /// The mean.
  pub mean: f64,
  /// The median (numpy's).
  pub median: f64,
  /// The smallest value.
  pub min: f64,
  /// The largest value.
  pub max: f64,
}

impl Summary {
  /// Summarises counts; NaN throughout for none.
  #[must_use]
  pub fn of(values: &[u32]) -> Self {
    let mut values: Vec<f64> = values.iter().map(|&value| f64::from(value)).collect();
    let mean = crate::stats::mean(&values);
    let median = crate::stats::median(&mut values);
    let min = values.first().copied().unwrap_or(f64::NAN);
    let max = values.last().copied().unwrap_or(f64::NAN);

    Self { mean, median, min, max }
  }
}

impl fmt::Display for Summary {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "mean {:.1}, median {}, range {} to {}",
      self.mean, self.median, self.min, self.max
    )
  }
}

/// How many queries were offered, scored and excluded.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Queries {
  /// Labelled queries offered.
  pub total: usize,
  /// Queries scored: the denominator.
  pub scored: usize,
  /// Queries excluded because no positive (or too few candidates) was in their gallery.
  pub excluded_no_positive: usize,
  /// Query rows dropped for having no stimulus.
  pub unlabelled: usize,
  /// Query rows dropped, by explicit opt-in, because their embedding held NaN or infinity.
  #[serde(default)]
  pub non_finite: usize,
}

/// Everything a number depends on besides the embeddings: what it was ranked against, what counted as correct,
/// over which queries, and what was fitted on what.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Basis {
  /// The dataset the queries come from.
  pub dataset: String,
  /// The gallery.
  pub gallery: GallerySpec,
  /// The gallery's key: a digest of every query and candidate it ranks.
  pub gallery_key: String,
  /// Which candidates are correct.
  pub positives: Positives,
  /// The query counts.
  pub queries: Queries,
  /// The denominator of every pooled value: the number of scored queries.
  pub denominator: usize,
  /// The candidates per scored query.
  pub candidates: Summary,
  /// What was fitted before scoring.
  pub fit: FitBasis,
  /// What the scored model was trained on, as declared.
  #[serde(default)]
  pub model: ModelFit,
  /// Candidates dropped, by explicit opt-in, because their embedding held NaN or infinity.
  #[serde(default)]
  pub non_finite_candidates: usize,
}

impl fmt::Display for Basis {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let key = self.gallery_key.get(..12).unwrap_or(&self.gallery_key);
    let queries = &self.queries;

    write!(
      f,
      "{} on a {} gallery (key {key}), positives: {}; {} of {} queries scored ({} excluded for no positive, {} \
       unlabelled), denominator {}; candidates per query: {}; {}; {}",
      self.dataset,
      self.gallery,
      self.positives,
      queries.scored,
      queries.total,
      queries.excluded_no_positive,
      queries.unlabelled,
      self.denominator,
      self.candidates,
      self.fit,
      self.model
    )?;

    if queries.non_finite > 0 || self.non_finite_candidates > 0 {
      write!(
        f,
        "; dropped for non-finite embeddings: {} queries, {} candidates",
        queries.non_finite, self.non_finite_candidates
      )?;
    }

    Ok(())
  }
}

/// A metric's comparison with one floor on the same queries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloorOutcome {
  /// The floor.
  pub floor: FloorSpec,
  /// The floor's value of the metric.
  pub value: f64,
  /// The paired bootstrap interval of the per-query difference, score minus floor.
  pub difference: Interval,
  /// Whether the difference's interval lies wholly above 0.
  pub cleared: bool,
  /// What the floor was fitted on (a features floor's standardisation); nothing for length and signatures.
  #[serde(default)]
  pub fit: FitBasis,
}

impl fmt::Display for FloorOutcome {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let verdict = if self.cleared { "cleared" } else { "not cleared" };

    write!(
      f,
      "{}: {:.4}, score minus floor {}, {verdict}",
      self.floor, self.value, self.difference
    )?;

    if self.fit != FitBasis::None {
      write!(f, " (floor {})", self.fit)?;
    }

    Ok(())
  }
}

/// One metric of one scoring.
///
/// `value` is public for code that computes with it, but every printed form goes through [`Display`](fmt::Display),
/// which writes the value with its interval, chance level, p-value, basis and floors together: there is no way to
/// print it bare.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Metric {
  /// Which metric.
  pub name: MetricName,
  /// The mean over scored queries.
  pub value: f64,
  /// Its percentile bootstrap interval over queries.
  pub ci: Interval,
  /// The mean over scored queries of each query's chance level.
  pub chance: f64,
  /// For top-K, the exact binomial probability of at least the observed hits at the chance level.
  pub p: Option<f64>,
  /// What the value depends on.
  pub basis: Basis,
  /// Its comparison with every floor, cleared or not.
  pub floors: Vec<FloorOutcome>,
}

impl Metric {
  /// The floors this metric clears.
  pub fn cleared(&self) -> impl Iterator<Item = &FloorOutcome> {
    self.floors.iter().filter(|outcome| outcome.cleared)
  }

  /// The value minus its chance level.
  #[must_use]
  pub fn lift(&self) -> f64 {
    self.value - self.chance
  }
}

impl fmt::Display for Metric {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "{} {:.4} {}, chance {:.4}",
      self.name, self.value, self.ci, self.chance
    )?;

    if let Some(p) = self.p {
      write!(f, ", binomial p {p:.3e}")?;
    }

    write!(f, "\n  basis: {}", self.basis)?;

    if self.floors.is_empty() {
      return f.write_str("\n  floors: none computed");
    }

    let cleared = self.floors.iter().filter(|outcome| outcome.cleared).count();
    write!(f, "\n  floors: {cleared} of {} cleared", self.floors.len())?;

    for outcome in &self.floors {
      write!(f, "\n    {outcome}")?;
    }

    Ok(())
  }
}

/// The mean of a per-query column, for pooled values.
pub(crate) fn pooled(values: &[f64]) -> f64 {
  values.iter().sum::<f64>() / as_f64(values.len().max(1))
}
