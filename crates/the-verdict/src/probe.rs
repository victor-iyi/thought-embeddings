//! Probes: how much of a brain-free quantity an embedding carries, by a regression fitted on the train readings and
//! scored on the queries, beside the same regression on permuted targets. A probe is not a retrieval metric, so it
//! travels in a report, never in a scorecard.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use the_store::{Cancel, Closed};

use crate::floor::{Standard, ridge_solve, transposed};
use crate::metric::nan_f64;
use crate::score::gemm_abt;
use crate::stats::as_f64;
use crate::{Embeddings, Fit, Readings, Stream, VerdictError};

/// The ridge of a probe on standardised embeddings.
pub const PROBE_RIDGE: f64 = 1.0;

/// The seed of a probe's permuted control; its stream 0 shuffles the train targets.
pub const PROBE_SEED: u64 = 0;

/// The brain-free quantity a probe regresses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ProbeTarget {
  /// The word count.
  Length,
}

/// What a probe found: the share of the target's variance on the queries that the embedding explains, and the same
/// for a fit on permuted targets.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProbeResult {
  /// The quantity regressed.
  pub target: ProbeTarget,
  /// `1 - residual / total` sum of squares on the scored queries; NaN when the queries' target does not vary.
  #[serde(deserialize_with = "nan_f64")]
  pub r2: f64,
  /// The same for the fit on permuted train targets: what the embedding explains of nothing.
  #[serde(deserialize_with = "nan_f64")]
  pub r2_control: f64,
  /// Train readings fitted on (those with a known target).
  pub fitted: usize,
  /// Queries scored (those with a known target).
  pub scored: usize,
  /// The rows the regression and the standardisation were fitted on.
  pub fit: Fit,
}

/// How much of the word count `embeddings` carry: a ridge regression of the word count on the embeddings,
/// standardised and fitted on the `train` readings, scored on the `queries`, beside the same regression on train
/// targets permuted with the counter-based draw. Readings without a word count are left out of both.
///
/// The embeddings are standardised per dimension on the train rows and the target centred on its train mean, so the
/// regression has an intercept; the solve is the floors' ridge solve, the same at any thread count.
///
/// # Errors
///
/// [`VerdictError::Shape`] when the embeddings are not one row per reading or a row is past them;
/// [`VerdictError::FitSawQueries`] when a train reading is a query or a reading of a query's subject;
/// [`VerdictError::NotApplicable`] when no train reading or no query has a word count (trials have none);
/// [`VerdictError::Cancelled`] when `cancel` fires.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Embeddings, ReadingColumns, Readings, length_probe};
///
/// // Eight readings by two subjects; the embedding's first value is the word count.
/// let lengths = [3, 5, 7, 9, 4, 6, 8, 10];
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into(), "B".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0, 0, 0, 0, 1, 1, 1, 1],
///   task: vec![0; 8],
///   stimulus: (1..=8).collect(),
///   length: lengths.to_vec(),
///   recording: None,
/// })?;
/// let embeddings = Embeddings::new(lengths.iter().flat_map(|&n| [f64::from(n), 1.0]).collect(), 2)?;
///
/// let probe = length_probe(&embeddings, &readings, &[0, 1, 2, 3], &[4, 5, 6, 7], &Cancel::new())?;
///
/// assert_eq!((probe.fitted, probe.scored), (4, 4));
/// assert!(probe.r2 > 0.5, "the length is in the embedding");
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn length_probe(
  embeddings: &Embeddings,
  readings: &Readings,
  train: &[usize],
  queries: &[usize],
  cancel: &Cancel,
) -> Result<ProbeResult, VerdictError> {
  if embeddings.len() != readings.len() {
    return Err(VerdictError::Shape(format!(
      "{} embeddings for {} readings",
      embeddings.len(),
      readings.len()
    )));
  }

  if let Some(&row) = train.iter().chain(queries).find(|&&row| row >= readings.len()) {
    return Err(VerdictError::Shape(format!(
      "reading {row} is past the {} readings",
      readings.len()
    )));
  }

  check_apart(readings, train, queries)?;
  cancel.check()?;

  let known = |rows: &[usize]| -> Vec<(usize, f64)> {
    rows
      .iter()
      .filter_map(|&row| readings.length(row).map(|length| (row, f64::from(length))))
      .collect()
  };
  let (fitted, scored) = (known(train), known(queries));

  if fitted.is_empty() || scored.is_empty() {
    return Err(VerdictError::NotApplicable(format!(
      "a length probe needs word counts: {} train readings and {} queries have one",
      fitted.len(),
      scored.len()
    )));
  }

  let rows: Vec<usize> = fitted.iter().map(|&(row, _)| row).collect();
  let standard = Standard::fit(embeddings, &rows)?;
  let dim = embeddings.dim();
  let n = rows.len();

  let ft = transposed(&standard.apply(embeddings, rows.iter().copied())?, n, dim);
  let queries_z = standard.apply(embeddings, scored.iter().map(|&(row, _)| row))?;
  let targets: Vec<f64> = fitted.iter().map(|&(_, length)| length).collect();
  let truth: Vec<f64> = scored.iter().map(|&(_, length)| length).collect();

  let shuffled = permuted(&targets);
  let [r2, r2_control] = fit_and_score(&ft, [&targets, &shuffled], &queries_z, &truth, dim)?;

  Ok(ProbeResult {
    target: ProbeTarget::Length,
    r2,
    r2_control,
    fitted: n,
    scored: scored.len(),
    fit: Fit::TrainSplit { rows },
  })
}

/// Refuses train readings that are queries or readings of a query's subject: the probe must not see what it scores.
fn check_apart(readings: &Readings, train: &[usize], queries: &[usize]) -> Result<(), VerdictError> {
  let scored: HashSet<usize> = queries.iter().copied().collect();
  let subjects: HashSet<u32> = queries.iter().map(|&row| readings.subject(row)).collect();

  if let Some(&row) = train.iter().find(|row| scored.contains(row)) {
    return Err(VerdictError::FitSawQueries(format!(
      "probe train row {row} is a scored query"
    )));
  }

  if let Some(&row) = train.iter().find(|&&row| subjects.contains(&readings.subject(row))) {
    return Err(VerdictError::FitSawQueries(format!(
      "probe train row {row} is a reading of held-out subject `{}`",
      readings.subject_name(row)
    )));
  }

  Ok(())
}

/// Fits each target (centred on its own mean) on the standardised train features `ft` (p rows of n) and returns the
/// R2 of each one's predictions for the standardised queries against `truth`.
///
/// The targets share one ridge system: `F^T F` is formed and factored once, and each target is its own column of the
/// solve. Each value is the bits a solve of that target alone gives, since every entry of a product and every
/// substitution depends on its own column only.
fn fit_and_score(
  ft: &[f64],
  targets: [&[f64]; 2],
  queries: &[f64],
  truth: &[f64],
  dim: usize,
) -> Result<[f64; 2], VerdictError> {
  let n = targets[0].len();
  let means = targets.map(|target| target.iter().sum::<f64>() / as_f64(n));
  let centred: Vec<f64> = targets
    .iter()
    .zip(means)
    .flat_map(|(target, mean)| target.iter().map(move |value| value - mean))
    .collect();
  let map = ridge_solve(ft, &centred, n, PROBE_RIDGE)?;

  // Row-major, one row per query, one column per target.
  let mut predicted = vec![0.0; truth.len() * targets.len()];

  gemm_abt(queries, &map, dim, &mut predicted);

  // Sums in query order, so each value is the same on any thread.
  let truth_mean = truth.iter().sum::<f64>() / as_f64(truth.len());
  let total: f64 = truth.iter().map(|actual| (actual - truth_mean).powi(2)).sum();
  let r2 = |column: usize| {
    let residual: f64 = truth
      .iter()
      .enumerate()
      .map(|(query, actual)| (actual - (predicted[query * targets.len() + column] + means[column])).powi(2))
      .sum();

    if total > 0.0 { 1.0 - residual / total } else { f64::NAN }
  };

  Ok([r2(0), r2(1)])
}

/// `values` in an order drawn from stream 0 of [`PROBE_SEED`] (Fisher-Yates).
fn permuted(values: &[f64]) -> Vec<f64> {
  let mut shuffled = values.to_vec();
  let mut stream = Stream::new(PROBE_SEED, 0);

  for at in (1..shuffled.len()).rev() {
    shuffled.swap(at, stream.index(at + 1));
  }

  shuffled
}
