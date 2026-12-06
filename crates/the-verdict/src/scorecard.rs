//! [`Scorecard`]: the metrics of one scoring with their floors, and the per-query values behind them.

mod balanced;

use std::fmt;

use serde::{Deserialize, Serialize};
use the_store::Cancel;

use crate::bits::{BITS_ALPHA, card_bits};
use crate::metric::{nan_f64_lists, nan_f64s, pooled};
use crate::rank::{KS, Ranking, rank_for_card};
use crate::stats::binomial::rate_tail;
use crate::stats::{Resampling, cluster_intervals, interval_table};
use crate::{
  Basis, Bits, Bootstrap, Fit, FitBasis, FloorInputs, FloorOutcome, FloorSpec, Gallery, Interval, Metric, MetricName,
  ModelFit, Presentation, Queries, Readings, Resampled, ScoreSource, Summary, VerdictError, floor_ranking,
};

pub use balanced::{BalancedFloor, BalancedMetric};

/// The context of one scoring: the dataset the number names, what was fitted, what the model was trained on, and how
/// intervals are resampled.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScoringContext {
  /// The dataset the queries come from.
  pub dataset: String,
  /// What was fitted before scoring, checked against the scored queries.
  pub fit: Fit,
  /// What the scored model was trained on, checked against the scored queries' subjects.
  #[serde(default)]
  pub model: ModelFit,
  /// The bootstrap behind every interval.
  pub bootstrap: Bootstrap,
}

/// The per-query values a scorecard pools, kept for paired comparisons and leave-one-subject-out summaries.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerQuery {
  /// The reading row of each scored query.
  pub rows: Vec<u32>,
  /// Each query's rank percentile.
  #[serde(deserialize_with = "nan_f64s")]
  pub rank_percentile: Vec<f64>,
  /// Each query's expected reciprocal rank.
  #[serde(deserialize_with = "nan_f64s")]
  pub reciprocal: Vec<f64>,
  /// The cut-offs of `hit_at`.
  pub ks: Vec<u32>,
  /// Per cut-off, each query's hit probability.
  #[serde(deserialize_with = "nan_f64_lists")]
  pub hit_at: Vec<Vec<f64>>,
}

/// The metrics of one scoring (top-1, top-5, top-10, MRR, rank percentile), each with its basis and floors, the
/// per-query values behind them, and the bits bound of its held-out subjects or the refusal that says why there is
/// none.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scorecard {
  /// The metrics, in the order top-1, top-5, top-10, MRR, rank percentile.
  pub metrics: Vec<Metric>,
  /// The per-query values.
  pub per_query: PerQuery,
  /// [`MetricName::BitsLowerBound`] over the scored subjects as clusters, at [`BITS_ALPHA`],
  /// with every floor's bound beside it; refused for one subject, an undeclared model or a gallery size that varies.
  #[serde(default)]
  pub bits: Bits,
  /// On a word-level gallery, top-K at every cut-off with each query word weighted once
  /// ([`Balanced`](crate::Balanced)), with its interval and its paired test against every floor; empty on any other
  /// gallery.
  #[serde(default, skip_serializing_if = "Vec::is_empty")]
  pub balanced: Vec<BalancedMetric>,
}

impl Scorecard {
  /// The metric `name`, when the scorecard has it.
  #[must_use]
  pub fn metric(&self, name: MetricName) -> Option<&Metric> {
    self.metrics.iter().find(|metric| metric.name == name)
  }
}

impl fmt::Display for Scorecard {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for (index, metric) in self.metrics.iter().enumerate() {
      if index > 0 {
        writeln!(f)?;
      }

      write!(f, "{metric}")?;
    }

    if !self.metrics.is_empty() {
      writeln!(f)?;
    }

    for balanced in &self.balanced {
      writeln!(f, "{balanced}")?;
    }

    write!(f, "{}", self.bits)
  }
}

/// The metrics a scorecard reports, in order.
const METRICS: [MetricName; 5] = [
  MetricName::Top(KS[0]),
  MetricName::Top(KS[1]),
  MetricName::Top(KS[2]),
  MetricName::Mrr,
  MetricName::RankPercentile,
];

/// A metric's per-query values and per-query chance levels in a ranking.
fn columns_of(ranking: &Ranking, name: MetricName) -> Result<(&[f64], &[f64]), VerdictError> {
  match name {
    MetricName::Top(k) => ranking
      .hits(k)
      .zip(ranking.chance_hits(k))
      .ok_or_else(|| VerdictError::Shape(format!("the ranking has no cut-off {k}"))),
    MetricName::Mrr => Ok((&ranking.reciprocal, &ranking.chance.reciprocal)),
    MetricName::RankPercentile => Ok((&ranking.rank_percentile, &ranking.chance.rank_percentile)),
    MetricName::BitsLowerBound => Err(VerdictError::Shape(
      "the bits lower bound has no per-query column: it is the scorecard's `bits`".into(),
    )),
    MetricName::BalancedTop(k) => Err(VerdictError::Shape(format!(
      "balanced top-{k} weighs queries by word: it is among the scorecard's `balanced` metrics"
    ))),
  }
}

/// Builds the scorecard of `ranking` on `gallery`, comparing it with each floor's ranking on the same queries.
///
/// Its bits bound ([`Bits`]) clusters the scored queries by subject and needs a declared model fit, one gallery size
/// and rankings made for a card ([`rank_for_card`], [`floor_ranking`]), which hold the hits at the bits cuts summed
/// per subject; otherwise the card carries the refusal, and a floor without a bound is listed with its own.
///
/// Each value is the mean over scored queries, its interval a percentile bootstrap over queries (over sentences,
/// each drawn with all its queries, when the context's fit splits over stimuli), its chance the mean of per-query
/// chance levels. A top-K metric carries the exact binomial tail of its rounded hit count at its chance
/// level. A floor is cleared when the paired bootstrap interval of the per-query difference lies above 0. Every
/// interval of the scorecard comes from one pass of resamples, each drawing its query indexes once.
///
/// A features floor's ranking must have been fitted on the context's fit, which is checked here with the readings
/// and recorded in its outcome.
///
/// # Errors
///
/// [`VerdictError::FitSawQueries`] when the context's fit saw a scored query or a held-out subject, or the model was
/// declared trained on a scored query's subject; [`VerdictError::Floor`] for a features floor when the context's fit
/// is not a train split; [`VerdictError::Unpaired`] when a floor scored other queries; [`VerdictError::Shape`] when
/// the ranking lacks a cut-off of [`KS`]; [`VerdictError::Cancelled`] when `cancel` fires between bootstrap
/// resamples.
pub fn scorecard(
  gallery: &Gallery,
  readings: &Readings,
  ranking: &Ranking,
  floors: &[(FloorSpec, Ranking)],
  context: &ScoringContext,
  cancel: &Cancel,
) -> Result<Scorecard, VerdictError> {
  let presentation = gallery.presentation(&ranking.queries);

  card_with(gallery, readings, ranking, floors, context, presentation, cancel)
}

/// [`scorecard`] with the presentation of `ranking`'s queries already read, as [`floor_scorecards`] reads it once
/// for every floor of a gallery; its examples show it.
fn card_with(
  gallery: &Gallery,
  readings: &Readings,
  ranking: &Ranking,
  floors: &[(FloorSpec, Ranking)],
  context: &ScoringContext,
  presentation: Option<Presentation>,
  cancel: &Cancel,
) -> Result<Scorecard, VerdictError> {
  context.fit.check(gallery, readings, &ranking.rows)?;
  // Under a split over stimuli every query subject trained: the fit's check on the stimuli guards it instead.
  if !context.fit.holds_out_stimuli() {
    context.model.check(readings, &ranking.rows)?;
  }

  let mut floor_fits = Vec::with_capacity(floors.len());

  for (spec, floor) in floors {
    ranking.check_paired(floor)?;
    floor_fits.push(floor_fit(spec, &context.fit)?);
  }

  let units = units_of(readings, ranking, &context.fit);
  let basis = basis_of(gallery, ranking, context, presentation, units.as_ref());

  // Columns in metric order, each metric's model column followed by its floors' columns.
  let width = 1 + floors.len();
  let mut columns: Vec<&[f64]> = Vec::with_capacity(METRICS.len() * width);
  let mut chances = Vec::with_capacity(METRICS.len());

  for name in METRICS {
    let (values, chance) = columns_of(ranking, name)?;
    columns.push(values);
    chances.push(chance);

    for (_, floor) in floors {
      columns.push(columns_of(floor, name)?.0);
    }
  }

  let pairs: Vec<(usize, usize)> = (0..METRICS.len())
    .flat_map(|metric| (1..width).map(move |floor| (metric * width, metric * width + floor)))
    .collect();
  let (plain, paired) = intervals(&columns, &pairs, units.as_ref(), &context.bootstrap, cancel)?;

  let mut metrics = Vec::with_capacity(METRICS.len());

  for (index, name) in METRICS.into_iter().enumerate() {
    let values = columns[index * width];
    let value = pooled(values);
    let chance = pooled(chances[index]);
    let p = match name {
      MetricName::Top(_) => Some(rate_tail(value, ranking.scored(), chance)),
      MetricName::Mrr | MetricName::RankPercentile | MetricName::BitsLowerBound | MetricName::BalancedTop(_) => None,
    };

    let outcomes = floors
      .iter()
      .zip(&floor_fits)
      .enumerate()
      .map(|(floor, ((spec, _), &fit))| {
        let difference = paired[index * floors.len() + floor];

        FloorOutcome {
          floor: spec.clone(),
          value: pooled(columns[index * width + 1 + floor]),
          difference,
          cleared: difference.above(0.0),
          fit,
        }
      })
      .collect();

    metrics.push(Metric {
      name,
      value,
      ci: plain[index * width],
      chance,
      p,
      basis: basis.clone(),
      floors: outcomes,
    });
  }

  let per_query = PerQuery {
    rows: ranking.rows.clone(),
    rank_percentile: ranking.rank_percentile.clone(),
    reciprocal: ranking.reciprocal.clone(),
    ks: ranking.ks.clone(),
    hit_at: ranking.hit_at.clone(),
  };

  let bits = card_bits(
    gallery,
    ranking,
    floors,
    &context.model,
    context.fit.held_out(),
    BITS_ALPHA,
  );
  let balanced = balanced::metrics(gallery, ranking, floors, units.as_ref(), &context.bootstrap, cancel)?;

  Ok(Scorecard {
    metrics,
    per_query,
    bits,
    balanced,
  })
}

/// The basis every metric of `ranking`'s card is reported on: its gallery, its query counts (those outside a
/// vocabulary included), its fit and model, and what its bootstrap drew (`units`, or queries one by one).
fn basis_of(
  gallery: &Gallery,
  ranking: &Ranking,
  context: &ScoringContext,
  presentation: Option<Presentation>,
  units: Option<&Resampling>,
) -> Basis {
  Basis {
    dataset: context.dataset.clone(),
    gallery: gallery.spec(),
    gallery_key: gallery.key(),
    positives: gallery.spec().positives(),
    queries: Queries {
      total: ranking.total + gallery.outside_vocabulary(),
      scored: ranking.scored(),
      excluded_no_positive: ranking.excluded_no_positive,
      unlabelled: ranking.unlabelled,
      non_finite: gallery.non_finite_queries(),
      outside_vocabulary: gallery.outside_vocabulary(),
    },
    denominator: ranking.scored(),
    candidates: Summary::of(&ranking.candidates),
    fit: context.fit.basis(),
    model: context.model.clone(),
    non_finite_candidates: gallery.non_finite_candidates(),
    presentation,
    resampled: units.map_or(Resampled::Queries, |units| Resampled::Units {
      clusters: units.clusters(),
    }),
  }
}

/// The unit-stimulus clusters of `ranking`'s scored queries when `fit` splits over stimuli, where the queries of one
/// sentence (its words, its readers) are not independent and a bootstrap must draw them together; `None` otherwise.
fn units_of(readings: &Readings, ranking: &Ranking, fit: &Fit) -> Option<Resampling> {
  if !fit.holds_out_stimuli() {
    return None;
  }

  let units: Vec<u64> = ranking
    .rows
    .iter()
    .map(|&row| readings.unit_stimulus(row as usize))
    .collect();

  Some(Resampling::by_keys(&units))
}

/// Every column's plain interval and every pair's paired one: by query, or by `units` when the queries cluster.
///
/// # Errors
///
/// The errors of [`interval_table`] and [`cluster_intervals`].
fn intervals(
  columns: &[&[f64]],
  pairs: &[(usize, usize)],
  units: Option<&Resampling>,
  bootstrap: &Bootstrap,
  cancel: &Cancel,
) -> Result<(Vec<Interval>, Vec<Interval>), VerdictError> {
  match units {
    Some(units) => cluster_intervals(columns, pairs, units, bootstrap, cancel),
    None => interval_table(columns, pairs, bootstrap, cancel),
  }
}

/// What floor `spec` was fitted on when its ranking was made with `fit`: a features floor is standardised on a
/// train split, a features-to-text floor standardised and mapped on one, the others fit nothing.
fn floor_fit(spec: &FloorSpec, fit: &Fit) -> Result<FitBasis, VerdictError> {
  match (spec, fit) {
    (
      FloorSpec::Features { .. } | FloorSpec::FeaturesToText { .. },
      Fit::TrainSplit { .. } | Fit::TrainStimuli { .. },
    ) => Ok(fit.basis()),
    (FloorSpec::Features { .. } | FloorSpec::FeaturesToText { .. }, _) => Err(VerdictError::Floor {
      floor: spec.to_string(),
      reason: "a features floor is standardised on a train split, and the scoring's fit is not one".into(),
    }),
    // A word floor reads the gallery's word facts: training frequencies counted, nothing standardised or mapped.
    (FloorSpec::Length { .. } | FloorSpec::Position | FloorSpec::Signature { .. } | FloorSpec::Word { .. }, _) => {
      Ok(FitBasis::None)
    }
  }
}

/// The scorecard of each floor ranking on its own, as if the floor were the model: its values, intervals, chance
/// levels and basis, for printing what a brain-free retriever reaches on this gallery.
///
/// # Errors
///
/// As [`scorecard`].
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{
///   Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, MetricName, ReadingColumns, Readings, ScoringContext,
///   floor_ranking, floor_scorecards,
/// };
///
/// // Two subjects read two sentences of different lengths: the length floor finds every positive.
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 0, 1, 1],
///   task: vec![0; 4],
///   stimulus: vec![1, 2, 1, 2],
///   length: vec![4, 9, 4, 9],
///   recording: None,
/// })?;
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &readings.rows_of(0), &readings.all_rows())?;
/// let spec = FloorSpec::Length { tol: 0 };
/// let ranking = floor_ranking(&spec, &gallery, &FloorInputs::default(), &Fit::None, &Cancel::new())?;
///
/// let cards = floor_scorecards(&gallery, &readings, &[(spec, ranking)], &ScoringContext::default(), &Cancel::new())?;
/// let top1 = cards[0].1.metric(MetricName::Top(1)).ok_or("top-1")?;
///
/// assert_eq!(top1.value, 1.0);
/// assert_eq!(top1.basis.denominator, 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn floor_scorecards(
  gallery: &Gallery,
  readings: &Readings,
  floors: &[(FloorSpec, Ranking)],
  context: &ScoringContext,
  cancel: &Cancel,
) -> Result<Vec<(FloorSpec, Scorecard)>, VerdictError> {
  // Every floor of one gallery scores the same queries (exclusion depends on the gallery alone), so their
  // presentation, a walk of the universe per query, is read once; a floor that scored others reads its own.
  let first = floors.first().map(|(_, ranking)| ranking);
  let shared = first.map(|ranking| gallery.presentation(&ranking.queries));

  floors
    .iter()
    .map(|(spec, ranking)| {
      let presentation = match (first, shared) {
        (Some(first), Some(shared)) if first.queries == ranking.queries => shared,
        _ => gallery.presentation(&ranking.queries),
      };

      Ok((
        spec.clone(),
        card_with(gallery, readings, ranking, &[], context, presentation, cancel)?,
      ))
    })
    .collect()
}

/// Scores `gallery` with `source` and every floor of `floors`, and builds the scorecard.
///
/// # Errors
///
/// The errors of [`rank_for_card`], [`floor_ranking`] and [`scorecard`].
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{
///   Cosine, Embeddings, FloorInputs, FloorSpec, Gallery, GallerySpec, MetricName, ReadingColumns, Readings,
///   ScoringContext, evaluate,
/// };
///
/// // Two subjects read four texts; each reading's embedding points at its text, so retrieval is perfect.
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 0, 0, 0, 1, 1, 1, 1],
///   task: vec![0; 8],
///   stimulus: vec![1, 2, 3, 4, 1, 2, 3, 4],
///   length: vec![5, 5, 6, 6, 5, 5, 6, 6],
///   recording: None,
/// })?;
/// let mut values = vec![0.0; 8 * 4];
/// for row in 0..8 {
///   values[row * 4 + row % 4] = 1.0;
/// }
/// let embeddings = Embeddings::new(values, 4)?;
///
/// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &readings.rows_of(0), &readings.all_rows())?;
/// let cosine = Cosine::new(&gallery, &embeddings, &embeddings)?;
/// let context = ScoringContext { dataset: "toy".into(), ..ScoringContext::default() };
/// let floors = FloorSpec::defaults(&FloorInputs::default());
///
/// let card = evaluate(&gallery, &readings, &cosine, &floors, &FloorInputs::default(), &context, &Cancel::new())?;
/// let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;
///
/// assert_eq!(top1.value, 1.0);
/// assert_eq!(top1.chance, 0.25);
/// assert_eq!(top1.basis.denominator, 4);
/// assert!(top1.to_string().contains("chance 0.2500"), "printing carries the chance level");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn evaluate(
  gallery: &Gallery,
  readings: &Readings,
  source: &dyn ScoreSource,
  floors: &[FloorSpec],
  inputs: &FloorInputs<'_>,
  context: &ScoringContext,
  cancel: &Cancel,
) -> Result<Scorecard, VerdictError> {
  let ranking = rank_for_card(gallery, source, cancel)?;
  let mut floor_rankings = Vec::with_capacity(floors.len());

  for spec in floors {
    floor_rankings.push((
      spec.clone(),
      floor_ranking(spec, gallery, inputs, &context.fit, cancel)?,
    ));
  }

  scorecard(gallery, readings, &ranking, &floor_rankings, context, cancel)
}
