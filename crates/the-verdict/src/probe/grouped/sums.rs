//! The sufficient sums behind a grouped probe's metric, and its interval over resampled groups.

use rayon::prelude::*;
use the_store::Cancel;

use super::{BOOTSTRAP_STREAM, Dense, PROBE_BOOTSTRAP, PROBE_SEED};
use crate::stats::as_f64;
use crate::{Stream, VerdictError};

/// The sufficient sums of a metric: per class, rows and hits; or rows, sum, sum of squares and residual squares.
#[derive(Clone)]
pub(super) enum Sums {
  /// Rows and correct predictions per class.
  Classes(Vec<(u64, u64)>),
  /// Rows, sum of labels, sum of squared labels, sum of squared residuals.
  Values(u64, f64, f64, f64),
}

impl Sums {
  /// Empty sums for `dense`'s metric.
  pub(super) fn new(dense: &Dense) -> Self {
    match dense {
      Dense::Classes(_, classes) => Self::Classes(vec![(0, 0); *classes]),
      Dense::Values(_) => Self::Values(0, 0.0, 0.0, 0.0),
    }
  }

  /// Adds one row `times` times.
  pub(super) fn add(&mut self, actual: f64, guess: f64, times: u64) {
    match self {
      Self::Classes(counts) => {
        #[expect(
          clippy::cast_possible_truncation,
          clippy::cast_sign_loss,
          reason = "a class code stored as a small non-negative float"
        )]
        let class = actual as usize;
        let hit = u64::from(actual.to_bits() == guess.to_bits());

        counts[class].0 += times;
        counts[class].1 += hit * times;
      }
      Self::Values(rows, sum, squares, residuals) => {
        #[expect(clippy::cast_precision_loss, reason = "counts of rows convert exactly")]
        let weight = times as f64;

        *rows += times;
        *sum += weight * actual;
        *squares += weight * actual * actual;
        *residuals += weight * (actual - guess).powi(2);
      }
    }
  }

  /// Adds another table of sums `times` times.
  pub(super) fn merge(&mut self, other: &Self, times: u64) {
    match (self, other) {
      (Self::Classes(counts), Self::Classes(more)) => {
        for (count, extra) in counts.iter_mut().zip(more) {
          count.0 += extra.0 * times;
          count.1 += extra.1 * times;
        }
      }
      (Self::Values(rows, sum, squares, residuals), Self::Values(more, extra, extra_squares, extra_residuals)) => {
        #[expect(clippy::cast_precision_loss, reason = "a resample's repeat count converts exactly")]
        let weight = times as f64;

        *rows += more * times;
        *sum += weight * extra;
        *squares += weight * extra_squares;
        *residuals += weight * extra_residuals;
      }
      _ => {}
    }
  }

  /// The metric: balanced accuracy over the classes with rows, or R2; NaN when undefined.
  pub(super) fn value(&self) -> f64 {
    match self {
      Self::Classes(counts) => {
        let recalls: Vec<f64> = counts
          .iter()
          .filter(|(rows, _)| *rows > 0)
          .map(|&(rows, hits)| ratio(hits, rows))
          .collect();

        if recalls.is_empty() {
          f64::NAN
        } else {
          recalls.iter().sum::<f64>() / as_f64(recalls.len())
        }
      }
      Self::Values(rows, sum, squares, residuals) => {
        #[expect(clippy::cast_precision_loss, reason = "counts of rows convert exactly")]
        let count = *rows as f64;
        let total = squares - sum * sum / count;

        if count > 0.0 && total > 0.0 {
          1.0 - residuals / total
        } else {
          f64::NAN
        }
      }
    }
  }
}

/// `part / whole` as a float.
#[expect(clippy::cast_precision_loss, reason = "counts of rows convert exactly")]
pub(super) fn ratio(part: u64, whole: u64) -> f64 {
  part as f64 / whole as f64
}

/// The metric over [`PROBE_BOOTSTRAP`] resamples of whole groups, sorted: each resample draws `groups` groups with
/// replacement and adds each drawn group's sums.
pub(super) fn resampled(
  dense: &Dense,
  truth: &[f64],
  predicted: &[f64],
  group_of: &[usize],
  groups: usize,
  cancel: &Cancel,
) -> Result<Vec<f64>, VerdictError> {
  let mut per_group = vec![Sums::new(dense); groups];

  for (position, (&actual, &guess)) in truth.iter().zip(predicted).enumerate() {
    per_group[group_of[position]].add(actual, guess, 1);
  }

  let mut values: Vec<f64> = (0..PROBE_BOOTSTRAP as u64)
    .into_par_iter()
    .map(|b| {
      cancel.check()?;

      let mut stream = Stream::new(PROBE_SEED, BOOTSTRAP_STREAM + b);
      let mut drawn = vec![0_u64; groups];

      for _ in 0..groups {
        drawn[stream.index(groups)] += 1;
      }

      let mut sums = Sums::new(dense);

      for (group, &times) in drawn.iter().enumerate() {
        if times > 0 {
          sums.merge(&per_group[group], times);
        }
      }

      Ok(sums.value())
    })
    .collect::<Result<_, VerdictError>>()?;

  values.retain(|value| !value.is_nan());
  values.sort_by(f64::total_cmp);

  Ok(values)
}
