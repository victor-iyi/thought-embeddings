//! Grouped probes: what a linear read-out of an embedding finds of a label, scored out of fold with whole groups
//! (stimuli, word types) held out together, beside a permutation null and an interval over resampled groups.

mod fit;
mod sums;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::{Cancel, Closed};

use super::{PROBE_RIDGE, PROBE_SEED, ProbeTarget};
use crate::metric::{nan_f64, nan_interval};
use crate::stats::{as_f64, quantile};
use crate::{Embeddings, Interval, Stream, VerdictError};

use self::fit::{Split, labels_in_order, metric, predict_fold};
use self::sums::resampled;

/// Folds of a grouped probe's cross-validation; fewer when there are fewer groups.
pub const PROBE_FOLDS: usize = 5;

/// Permuted refits behind a grouped probe's p-value, which then resolves to 1 / (this + 1).
pub const PROBE_PERMUTATIONS: usize = 99;

/// Resamples of whole groups behind a grouped probe's interval.
pub const PROBE_BOOTSTRAP: usize = 1000;

/// The confidence level of a grouped probe's interval.
pub const PROBE_LEVEL: f64 = 0.95;

// Above this the products of one fold grow past a few seconds and the transposed features past a hundred megabytes.
/// The most rows a grouped probe reads: above it, whole groups are drawn in a seeded order until the next would not fit.
pub const MAX_PROBE_ROWS: usize = 20_000;

// The true targets and every permutation's are solved against one fold's features; a chunk bounds the transposed
// target table to this many columns of the fold's rows.
/// The most target columns one ridge solve carries.
const MAX_SOLVE_COLUMNS: usize = 256;

/// The stream of [`PROBE_SEED`] that deals groups to folds.
const FOLD_STREAM: u64 = 1;

/// The stream of [`PROBE_SEED`] that orders groups for the row bound.
const BOUND_STREAM: u64 = 2;

/// The first stream of [`PROBE_SEED`] that permutes labels; permutation `b` draws from this plus `b`.
const PERMUTATION_STREAM: u64 = 1 << 16;

/// The first stream of [`PROBE_SEED`] that resamples groups; resample `b` draws from this plus `b`.
const BOOTSTRAP_STREAM: u64 = 1 << 32;

/// What a grouped probe holds out together, so no member of a held-out group is ever fitted on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Grouping {
  /// Every reading of one stimulus: a subject or task probe cannot lean on the stimulus.
  Stimulus,
  /// Every occurrence of one word type: a word-property probe cannot memorise the word.
  WordType,
}

/// How a grouped probe scores its out-of-fold predictions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum ProbeMetric {
  /// The mean over classes of each class's recall; chance is one over the classes, whatever their sizes.
  BalancedAccuracy,
  /// `1 - residual / total` sum of squares over every scored row; chance is 0.
  R2,
}

/// The label a grouped probe predicts, one per feature row; `None` where it is unknown, and such rows are left out.
#[derive(Clone, Debug, PartialEq)]
pub enum ProbeLabels {
  /// A class code per row: a one-vs-rest ridge classifier, scored by balanced accuracy.
  Classes(Vec<Option<u32>>),
  /// A value per row: a ridge regression, scored by R2.
  Values(Vec<Option<f64>>),
}

impl ProbeLabels {
  /// The number of rows the labels cover.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::ProbeLabels;
  ///
  /// assert_eq!(ProbeLabels::Values(vec![Some(1.0), None]).len(), 2);
  /// ```
  #[must_use]
  pub fn len(&self) -> usize {
    match self {
      Self::Classes(codes) => codes.len(),
      Self::Values(values) => values.len(),
    }
  }

  /// Whether the labels cover no row.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::ProbeLabels;
  ///
  /// assert!(ProbeLabels::Classes(Vec::new()).is_empty());
  /// ```
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Whether row `row` has a finite label.
  fn known(&self, row: usize) -> bool {
    match self {
      Self::Classes(codes) => codes[row].is_some(),
      Self::Values(values) => values[row].is_some_and(f64::is_finite),
    }
  }
}

/// One grouped probe to run: which rows of which features, the label and the group of every row.
#[derive(Clone, Copy, Debug)]
pub struct GroupedRequest<'a> {
  /// The quantity probed, as the result names it.
  pub target: ProbeTarget,
  /// The features: an embedding, or brain-free features for the probe's floor.
  pub features: &'a Embeddings,
  /// The rows of `features` to use; rows without a label are left out.
  pub rows: &'a [usize],
  /// One label per row of `features`.
  pub labels: &'a ProbeLabels,
  /// One group per row of `features`: rows of a group are always in the same fold.
  pub groups: &'a [u64],
  /// What the groups are.
  pub grouping: Grouping,
}

/// What a grouped probe found, with what it rests on: its metric, interval, chance level, permutation p-value, and
/// the rows, groups and folds behind it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GroupedProbe {
  /// The quantity probed.
  pub target: ProbeTarget,
  /// How it is scored.
  pub metric: ProbeMetric,
  /// The metric of the out-of-fold predictions; NaN when the scored labels do not vary.
  #[serde(deserialize_with = "nan_f64")]
  pub value: f64,
  /// The percentile interval of the metric over resampled groups, at [`PROBE_LEVEL`].
  #[serde(deserialize_with = "nan_interval")]
  pub ci: Interval,
  /// The metric a predictor that ignores the features scores in expectation.
  pub chance: f64,
  /// `(1 + permutations at least as high) / (1 + permutations)`: the same cross-validation on permuted labels.
  pub p_permutation: f64,
  /// The permutations run.
  pub permutations: usize,
  /// What each fold held out together.
  pub grouping: Grouping,
  /// The folds.
  pub folds: usize,
  /// The rows scored.
  pub rows: usize,
  /// The groups they fall in.
  pub groups: usize,
  /// The classes among the rows; 0 for a regression.
  pub classes: usize,
  /// The resampled metrics, sorted: what the interval is read from, kept for a caller that needs another level.
  #[serde(skip)]
  pub replicates: Vec<f64>,
}

impl GroupedProbe {
  /// The percentile interval of the resampled metric at `level` (0.90 for a test at 0.05 on each side).
  ///
  /// # Examples
  ///
  /// See [`grouped_probe`].
  #[must_use]
  pub fn interval(&self, level: f64) -> Interval {
    if self.replicates.is_empty() {
      return Interval::unknown(level);
    }

    let tail = (1.0 - level) / 2.0;

    Interval {
      low: quantile(&self.replicates, tail),
      high: quantile(&self.replicates, 1.0 - tail),
      level,
    }
  }

  /// The standard deviation of the resampled metric: the metric's standard error over groups.
  ///
  /// # Examples
  ///
  /// See [`grouped_probe`].
  #[must_use]
  pub fn standard_error(&self) -> f64 {
    let count = as_f64(self.replicates.len());

    if count < 2.0 {
      return f64::NAN;
    }

    let mean = self.replicates.iter().sum::<f64>() / count;

    (self.replicates.iter().map(|value| (value - mean).powi(2)).sum::<f64>() / (count - 1.0)).sqrt()
  }
}

/// The scored rows' labels, dense: class codes `0..classes`, or values.
enum Dense {
  /// Class codes and how many classes there are.
  Classes(Vec<usize>, usize),
  /// Values.
  Values(Vec<f64>),
}

impl Dense {
  /// Values per prediction: one per class, or one.
  fn width(&self) -> usize {
    match self {
      Self::Classes(_, classes) => *classes,
      Self::Values(_) => 1,
    }
  }
}

/// A linear probe of `request.labels` on `request.features`, cross-validated over folds of whole groups.
///
/// Groups are dealt to [`PROBE_FOLDS`] folds in a seeded order, so a group's rows are never on both sides of a fold.
/// In each fold the features are standardised on the fold's training rows and a ridge ([`PROBE_RIDGE`]) is fitted
/// to the training labels: one-hot and centred for classes (one-vs-rest, the highest score predicts), centred for
/// values. The out-of-fold predictions of every row are scored once. The same is done for [`PROBE_PERMUTATIONS`]
/// permutations of the labels over the rows (each fold's one factorisation serves them all), which gives the p-value,
/// and the scored predictions are resampled by whole groups [`PROBE_BOOTSTRAP`] times for the interval. Above
/// [`MAX_PROBE_ROWS`] rows, whole groups are drawn in a seeded order until the rows fit.
///
/// Every draw is counter-based and every sum runs in row order, so the result is the same at any thread count.
///
/// # Errors
///
/// [`VerdictError::Shape`] when the labels or groups are not one per feature row, or a row is past them;
/// [`VerdictError::NotApplicable`] when fewer than two groups, or fewer than two classes, have labelled rows;
/// [`VerdictError::Cancelled`] when `cancel` fires.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Embeddings, Grouping, GroupedRequest, ProbeLabels, ProbeMetric, ProbeTarget, grouped_probe};
///
/// // Forty rows in twenty groups of two; the first feature is the class, the second a constant.
/// let classes: Vec<u32> = (0..40).map(|row| row % 2).collect();
/// let features = Embeddings::new(classes.iter().flat_map(|&class| [f64::from(class), 1.0]).collect(), 2)?;
/// let labels = ProbeLabels::Classes(classes.iter().map(|&class| Some(class)).collect());
/// let groups: Vec<u64> = (0..40).map(|row| row / 2).collect();
/// let rows: Vec<usize> = (0..40).collect();
///
/// let probe = grouped_probe(
///   &GroupedRequest {
///     target: ProbeTarget::Task,
///     features: &features,
///     rows: &rows,
///     labels: &labels,
///     groups: &groups,
///     grouping: Grouping::Stimulus,
///   },
///   &Cancel::new(),
/// )?;
///
/// assert_eq!(probe.metric, ProbeMetric::BalancedAccuracy);
/// assert_eq!((probe.value, probe.chance), (1.0, 0.5));
/// assert!(probe.p_permutation <= 0.02 && probe.interval(0.9).low > 0.9 && probe.standard_error() < 0.1);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn grouped_probe(request: &GroupedRequest<'_>, cancel: &Cancel) -> Result<GroupedProbe, VerdictError> {
  let GroupedRequest {
    target,
    features,
    rows,
    labels,
    groups,
    grouping,
  } = *request;

  if labels.len() != features.len() || groups.len() != features.len() {
    return Err(VerdictError::Shape(format!(
      "{} labels and {} groups for {} feature rows",
      labels.len(),
      groups.len(),
      features.len()
    )));
  }

  if let Some(row) = rows.iter().find(|&&row| row >= features.len()) {
    return Err(VerdictError::Shape(format!(
      "row {row} is past the {} feature rows",
      features.len()
    )));
  }

  cancel.check()?;

  let known: Vec<usize> = rows.iter().copied().filter(|&row| labels.known(row)).collect();
  let scored = bounded(&known, groups);
  let (group_of, group_count) = dense_groups(&scored, groups);

  if group_count < 2 {
    return Err(VerdictError::NotApplicable(format!(
      "a grouped probe needs two groups with labels, found {group_count}"
    )));
  }

  let dense = dense_labels(labels, &scored);

  if let Dense::Classes(_, classes) = &dense
    && *classes < 2
  {
    return Err(VerdictError::NotApplicable(format!(
      "a classifier probe needs two classes, found {classes}"
    )));
  }

  let folds = PROBE_FOLDS.min(group_count);
  let fold_of_group = deal(group_count, folds);
  let fold_of: Vec<usize> = group_of.iter().map(|&group| fold_of_group[group]).collect();
  let orders = permutations(scored.len());

  // Sets of predictions: the true labels first, then each permutation's.
  let mut predictions = vec![vec![0.0; scored.len()]; orders.len() + 1];

  // Folds run one after another: each one's products and solve already fill the pool.
  for fold in 0..folds {
    cancel.check()?;

    let split = Split::of(&fold_of, fold);

    predict_fold(features, &scored, &split, &dense, &orders, &mut predictions, cancel)?;
  }

  let truth = |set: usize| labels_in_order(&dense, set.checked_sub(1).map(|b| orders[b].as_slice()));
  let values: Vec<f64> = (0..predictions.len())
    .into_par_iter()
    .map(|set| metric(&dense, &truth(set), &predictions[set]))
    .collect();

  let value = values[0];
  let above = values[1..].iter().filter(|&&permuted| permuted >= value).count();
  let p_permutation = as_f64(above + 1) / as_f64(orders.len() + 1);
  let replicates = resampled(&dense, &truth(0), &predictions[0], &group_of, group_count, cancel)?;

  let (metric_name, chance, classes) = match &dense {
    Dense::Classes(_, classes) => (ProbeMetric::BalancedAccuracy, 1.0 / as_f64(*classes), *classes),
    Dense::Values(_) => (ProbeMetric::R2, 0.0, 0),
  };

  let mut probe = GroupedProbe {
    target,
    metric: metric_name,
    value,
    ci: Interval::unknown(PROBE_LEVEL),
    chance,
    p_permutation,
    permutations: orders.len(),
    grouping,
    folds,
    rows: scored.len(),
    groups: group_count,
    classes,
    replicates,
  };
  probe.ci = probe.interval(PROBE_LEVEL);

  Ok(probe)
}

/// `known` when it fits [`MAX_PROBE_ROWS`], else the rows of whole groups taken in a seeded order while they fit,
/// in row order.
fn bounded(known: &[usize], groups: &[u64]) -> Vec<usize> {
  if known.len() <= MAX_PROBE_ROWS {
    return known.to_vec();
  }

  let mut distinct: Vec<u64> = known.iter().map(|&row| groups[row]).collect();
  distinct.sort_unstable();
  distinct.dedup();
  shuffle(&mut distinct, &mut Stream::new(PROBE_SEED, BOUND_STREAM));

  let mut sizes = std::collections::HashMap::new();

  for &row in known {
    *sizes.entry(groups[row]).or_insert(0_usize) += 1;
  }

  let mut kept = std::collections::HashSet::new();
  let mut total = 0;

  for group in distinct {
    let size = sizes[&group];

    if total + size > MAX_PROBE_ROWS {
      continue;
    }

    total += size;
    kept.insert(group);
  }

  known
    .iter()
    .copied()
    .filter(|row| kept.contains(&groups[*row]))
    .collect()
}

/// Each scored row's group as an index into the sorted distinct groups, and how many there are.
fn dense_groups(scored: &[usize], groups: &[u64]) -> (Vec<usize>, usize) {
  let mut distinct: Vec<u64> = scored.iter().map(|&row| groups[row]).collect();
  distinct.sort_unstable();
  distinct.dedup();

  let group_of = scored
    .iter()
    .map(|&row| distinct.binary_search(&groups[row]).unwrap_or(0))
    .collect();

  (group_of, distinct.len())
}

/// The scored rows' labels: class codes renumbered in rising order, or values.
fn dense_labels(labels: &ProbeLabels, scored: &[usize]) -> Dense {
  match labels {
    ProbeLabels::Classes(codes) => {
      let present: Vec<u32> = scored.iter().filter_map(|&row| codes[row]).collect();
      let mut distinct = present.clone();
      distinct.sort_unstable();
      distinct.dedup();

      let dense = present
        .iter()
        .map(|code| distinct.binary_search(code).unwrap_or(0))
        .collect();

      Dense::Classes(dense, distinct.len())
    }
    ProbeLabels::Values(values) => Dense::Values(scored.iter().filter_map(|&row| values[row]).collect()),
  }
}

/// The fold of each of `groups` groups: a seeded order of the groups, dealt round-robin to `folds` folds, so the
/// folds differ in size by at most one group.
fn deal(groups: usize, folds: usize) -> Vec<usize> {
  let mut order: Vec<usize> = (0..groups).collect();
  shuffle(&mut order, &mut Stream::new(PROBE_SEED, FOLD_STREAM));

  let mut fold_of = vec![0; groups];

  for (place, &group) in order.iter().enumerate() {
    fold_of[group] = place % folds;
  }

  fold_of
}

/// [`PROBE_PERMUTATIONS`] orders of `rows` positions: row `i` of permutation `b` takes the label of row `order[i]`.
fn permutations(rows: usize) -> Vec<Vec<u32>> {
  (0..PROBE_PERMUTATIONS as u64)
    .into_par_iter()
    .map(|b| {
      let mut order: Vec<u32> = (0..rows).map(|row| u32::try_from(row).unwrap_or(u32::MAX)).collect();
      shuffle(&mut order, &mut Stream::new(PROBE_SEED, PERMUTATION_STREAM + b));

      order
    })
    .collect()
}

/// Fisher-Yates over `values` with draws from `stream`.
fn shuffle<T>(values: &mut [T], stream: &mut Stream) {
  for at in (1..values.len()).rev() {
    values.swap(at, stream.index(at + 1));
  }
}
