//! [`Metric`]: a value that never travels without its interval, its chance level, its basis and its floors.

use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize};

use the_store::Key;

use crate::gallery::short_key;
use crate::stats::as_f64;
use crate::{FitBasis, FloorSpec, GallerySpec, Interval, ModelFit, Positives, Presentation};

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
  /// A lower confidence bound on the bits the first positive's rank carries, `log2 N - H(R)`, over held-out clusters
  /// scored by one model ([`Bits`](crate::Bits)); a scorecard holds it beside its metrics, not among them.
  BitsLowerBound,
  /// Top-K with each query word weighted once ([`Balanced`](crate::Balanced)); a scorecard holds it among its
  /// `balanced` metrics, not among its metrics.
  BalancedTop(u32),
}

impl MetricName {
  /// The name a caller looks the metric up by: `top-K`, `mrr`, `rank_percentile`, `bits_lower_bound` or
  /// `balanced_top-K`; [`FromStr`] reads back the first three, the metrics a scorecard holds, and refuses the last
  /// two, which name the scorecard's `bits` ([`Bits`](crate::Bits)) and its `balanced` metrics, held apart.
  ///
  /// [`Display`](fmt::Display) is the prose form (`MRR`, `rank percentile`, `bits lower bound`, `balanced top-K`).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::MetricName;
  ///
  /// assert_eq!(MetricName::Top(5).name(), "top-5");
  /// assert_eq!("rank_percentile".parse(), Ok(MetricName::RankPercentile));
  /// assert_eq!(MetricName::BitsLowerBound.name(), "bits_lower_bound");
  /// assert!("bits_lower_bound".parse::<MetricName>().is_err(), "a card's `bits`, never one of its metrics");
  /// assert!("MRR".parse::<MetricName>().is_err());
  /// assert_eq!(MetricName::BalancedTop(10).name(), "balanced_top-10");
  /// assert_eq!(MetricName::BalancedTop(10).to_string(), "balanced top-10");
  /// assert!("balanced_top-10".parse::<MetricName>().is_err(), "a card's `balanced`, never one of its metrics");
  /// ```
  #[must_use]
  pub fn name(self) -> Cow<'static, str> {
    match self {
      Self::Top(k) => Cow::Owned(format!("top-{k}")),
      Self::Mrr => Cow::Borrowed("mrr"),
      Self::RankPercentile => Cow::Borrowed("rank_percentile"),
      Self::BitsLowerBound => Cow::Borrowed("bits_lower_bound"),
      Self::BalancedTop(k) => Cow::Owned(format!("balanced_top-{k}")),
    }
  }
}

/// A metric name [`MetricName::name`] did not write, or `bits_lower_bound`, which no scorecard holds among its metrics.
///
/// # Examples
///
/// ```
/// let error = "accuracy".parse::<the_verdict::MetricName>().unwrap_err();
/// assert!(error.to_string().starts_with(r#"unknown metric "accuracy"; choose one of top-K, mrr, rank_percentile"#));
/// assert!(error.to_string().ends_with("(the bits lower bound is a scorecard's `bits`, not one of its metrics)"));
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
  "unknown metric {0:?}; choose one of top-K, mrr, rank_percentile (the bits lower bound is a scorecard's `bits`, not \
   one of its metrics)"
)]
pub struct UnknownMetric(pub String);

impl FromStr for MetricName {
  type Err = UnknownMetric;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    match text {
      "mrr" => Ok(Self::Mrr),
      "rank_percentile" => Ok(Self::RankPercentile),
      other => other
        .strip_prefix("top-")
        .and_then(|k| k.parse().ok())
        .map(Self::Top)
        .ok_or_else(|| UnknownMetric(text.to_owned())),
    }
  }
}

impl fmt::Display for MetricName {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Top(k) => write!(f, "top-{k}"),
      Self::Mrr => f.write_str("MRR"),
      Self::RankPercentile => f.write_str("rank percentile"),
      Self::BitsLowerBound => f.write_str("bits lower bound"),
      Self::BalancedTop(k) => write!(f, "balanced top-{k}"),
    }
  }
}

/// A distribution in four numbers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Summary {
  /// The mean.
  #[serde(deserialize_with = "nan_f64")]
  pub mean: f64,
  /// The median: the middle value, or the mean of the two middle values.
  #[serde(deserialize_with = "nan_f64")]
  pub median: f64,
  /// The smallest value.
  #[serde(deserialize_with = "nan_f64")]
  pub min: f64,
  /// The largest value.
  #[serde(deserialize_with = "nan_f64")]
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
///
/// # Examples
///
/// ```
/// use the_verdict::Queries;
///
/// // A vocabulary gallery: 100 labelled test words, 40 of them outside the vocabulary.
/// let queries = Queries { total: 100, scored: 55, excluded_no_positive: 5, unlabelled: 0, non_finite: 0, outside_vocabulary: 40 };
///
/// assert_eq!(queries.in_vocabulary_share(), Some(0.6));
/// assert_eq!(Queries { outside_vocabulary: 0, ..queries }.in_vocabulary_share(), None, "not a vocabulary gallery");
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Queries {
  /// Labelled queries offered, those outside a vocabulary gallery's words included.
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
  /// Labelled query rows of a vocabulary gallery dropped because their word is not among its words: never scored, so
  /// a number on the gallery speaks only for the rest.
  #[serde(default, skip_serializing_if = "is_zero")]
  pub outside_vocabulary: usize,
}

impl Queries {
  /// The share of the labelled queries whose word is in the vocabulary; `None` when none was outside it.
  #[must_use]
  pub fn in_vocabulary_share(&self) -> Option<f64> {
    (self.outside_vocabulary > 0 && self.total > 0)
      .then(|| as_f64(self.total - self.outside_vocabulary.min(self.total)) / as_f64(self.total))
  }
}

/// What a bootstrap behind a metric's intervals drew: queries one by one, or the queries of one unit stimulus (a
/// sentence) together, as a split over stimuli needs, since one sentence's words and readers are not independent.
///
/// # Examples
///
/// ```
/// use the_verdict::Resampled;
///
/// assert_eq!(Resampled::default().to_string(), "resampled by query");
/// assert_eq!(Resampled::Units { clusters: 40 }.to_string(), "resampled by sentence (40 clusters)");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Resampled {
  /// Every query drawn on its own.
  #[default]
  Queries,
  /// The queries of one unit stimulus drawn together.
  Units {
    /// The clusters a resample draws from.
    clusters: usize,
  },
}

impl Resampled {
  /// Whether every query was drawn on its own: the default, left out of a card so a card written before stays the
  /// same bytes.
  #[must_use]
  pub const fn by_query(&self) -> bool {
    matches!(self, Self::Queries)
  }
}

/// Whether a count is zero: a count added later is left out of a card when zero, so older cards keep their bytes.
#[expect(
  clippy::trivially_copy_pass_by_ref,
  reason = "serde's `skip_serializing_if` passes the field by reference"
)]
const fn is_zero(count: &usize) -> bool {
  *count == 0
}

impl fmt::Display for Resampled {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Queries => f.write_str("resampled by query"),
      Self::Units { clusters } => write!(f, "resampled by sentence ({clusters} clusters)"),
    }
  }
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
  pub gallery_key: Key,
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
  /// What the presentation order lets a reader gallery's number mean ([`Gallery::presentation`]); `None` on a text
  /// gallery.
  ///
  /// [`Gallery::presentation`]: crate::Gallery::presentation
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub presentation: Option<Presentation>,
  /// What every interval's bootstrap drew.
  #[serde(default, skip_serializing_if = "Resampled::by_query")]
  pub resampled: Resampled,
}

impl fmt::Display for Basis {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let key = short_key(&self.gallery_key);
    let queries = &self.queries;

    write!(
      f,
      "{} on a {} gallery (key {key}), positives: {}; {} of {} queries scored ({} excluded for no positive, {} \
       unlabelled",
      self.dataset,
      self.gallery,
      self.positives,
      queries.scored,
      queries.total,
      queries.excluded_no_positive,
      queries.unlabelled,
    )?;

    if let Some(share) = queries.in_vocabulary_share() {
      write!(
        f,
        ", {} outside the vocabulary: {:.1}% in it",
        queries.outside_vocabulary,
        share * 100.0
      )?;
    }

    write!(
      f,
      "), denominator {}; candidates per query: {}; {}; {}",
      self.denominator, self.candidates, self.fit, self.model
    )?;

    // Drawing by query is what every interval did before clusters existed, so only a clustered draw is named.
    if !self.resampled.by_query() {
      write!(f, "; {}", self.resampled)?;
    }

    if let Some(presentation) = self.presentation {
      write!(f, "; {presentation}")?;
    }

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
  #[serde(deserialize_with = "nan_f64")]
  pub value: f64,
  /// The paired bootstrap interval of the per-query difference, score minus floor.
  #[serde(deserialize_with = "nan_interval")]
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
  #[serde(deserialize_with = "nan_f64")]
  pub value: f64,
  /// Its percentile bootstrap interval over queries.
  #[serde(deserialize_with = "nan_interval")]
  pub ci: Interval,
  /// The mean over scored queries of each query's chance level.
  #[serde(deserialize_with = "nan_f64")]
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

// JSON has no NaN: serde writes it as `null`, which a plain `f64` refuses to read. An unknown interval and a spread
// of fewer than two folds are NaN, so every float that can be NaN reads `null` back as NaN, and a card rewritten
// after reading is the same bytes.
/// Reads a float written as a number, or as `null` for NaN.
pub(crate) fn nan_f64<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
  Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or(f64::NAN))
}

/// Reads a list of floats, each a number or `null` for NaN.
pub(crate) fn nan_f64s<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f64>, D::Error> {
  let values = Vec::<Option<f64>>::deserialize(deserializer)?;

  Ok(values.into_iter().map(|value| value.unwrap_or(f64::NAN)).collect())
}

/// Reads lists of floats, each a number or `null` for NaN.
pub(crate) fn nan_f64_lists<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<Vec<f64>>, D::Error> {
  let lists = Vec::<Vec<Option<f64>>>::deserialize(deserializer)?;

  Ok(
    lists
      .into_iter()
      .map(|values| values.into_iter().map(|value| value.unwrap_or(f64::NAN)).collect())
      .collect(),
  )
}

/// Reads an [`Interval`] whose bounds may be `null` (an unknown interval).
pub(crate) fn nan_interval<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Interval, D::Error> {
  /// The interval's fields as written.
  #[derive(Deserialize)]
  struct Written {
    /// The lower bound, `null` when unknown.
    #[serde(deserialize_with = "nan_f64")]
    low: f64,
    /// The upper bound, `null` when unknown.
    #[serde(deserialize_with = "nan_f64")]
    high: f64,
    /// The confidence level.
    #[serde(deserialize_with = "nan_f64")]
    level: f64,
  }

  let Written { low, high, level } = Written::deserialize(deserializer)?;

  Ok(Interval { low, high, level })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_metric_keeps_its_stored_form_and_its_lookup_name_reads_back_but_the_bits_bound_is_refused()
  -> Result<(), serde_json::Error> {
    let named = [
      (MetricName::Top(5), r#"{"metric":"top","k":5}"#, "top-5"),
      (MetricName::Mrr, r#"{"metric":"mrr"}"#, "mrr"),
      (
        MetricName::RankPercentile,
        r#"{"metric":"rank_percentile"}"#,
        "rank_percentile",
      ),
    ];

    for (metric, stored, name) in named {
      assert_eq!(serde_json::to_string(&metric)?, stored);
      assert_eq!(metric.name(), name);
      assert_eq!(name.parse(), Ok(metric));
    }

    // The bound keeps its stored form, but its name is refused as a lookup: no card holds it among its metrics.
    let bits = MetricName::BitsLowerBound;

    assert_eq!(serde_json::to_string(&bits)?, r#"{"metric":"bits_lower_bound"}"#);
    assert_eq!(
      bits.name().parse::<MetricName>(),
      Err(UnknownMetric("bits_lower_bound".into()))
    );

    assert_eq!("top-x".parse::<MetricName>(), Err(UnknownMetric("top-x".into())));

    Ok(())
  }
}
