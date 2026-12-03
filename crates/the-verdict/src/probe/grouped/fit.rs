//! The out-of-fold fit of a grouped probe: one ridge solve per fold for the true labels and every permutation,
//! and the metric of what it predicts.

use rayon::prelude::*;
use the_store::Cancel;

use super::sums::Sums;
use super::{Dense, MAX_SOLVE_COLUMNS, PROBE_RIDGE};
use crate::floor::{Standard, ridge_solve, transposed};
use crate::score::gemm_abt;
use crate::stats::as_f64;
use crate::{Embeddings, VerdictError};

/// The scored rows of one fold: positions into the scored rows on each side.
pub(super) struct Split {
  /// Positions fitted on.
  train: Vec<usize>,
  /// Positions predicted.
  test: Vec<usize>,
}

impl Split {
  /// The positions whose fold is `fold` (test) and the rest (train).
  pub(super) fn of(fold_of: &[usize], fold: usize) -> Self {
    let (test, train): (Vec<usize>, Vec<usize>) = (0..fold_of.len()).partition(|&at| fold_of[at] == fold);

    Self { train, test }
  }
}

/// The dense labels in row order, as permutation `order` (if any) hands them out, as floats (class codes for classes).
pub(super) fn labels_in_order(dense: &Dense, order: Option<&[u32]>) -> Vec<f64> {
  let at = |position: usize| order.map_or(position, |order| order[position] as usize);

  match dense {
    Dense::Classes(codes, _) => (0..codes.len()).map(|position| as_f64(codes[at(position)])).collect(),
    Dense::Values(values) => (0..values.len()).map(|position| values[at(position)]).collect(),
  }
}

/// Fits one fold for the true labels and every permutation, and writes the predictions of its test positions into
/// each set of `predictions`.
pub(super) fn predict_fold(
  features: &Embeddings,
  scored: &[usize],
  split: &Split,
  dense: &Dense,
  orders: &[Vec<u32>],
  predictions: &mut [Vec<f64>],
  cancel: &Cancel,
) -> Result<(), VerdictError> {
  let train_rows: Vec<usize> = split.train.iter().map(|&at| scored[at]).collect();
  let test_rows: Vec<usize> = split.test.iter().map(|&at| scored[at]).collect();
  let (n, dim, width) = (train_rows.len(), features.dim(), dense.width());

  if n == 0 || test_rows.is_empty() {
    return Ok(());
  }

  let standard = Standard::fit(features, &train_rows)?;
  let ft = transposed(&standard.apply(features, train_rows.iter().copied())?, n, dim);
  let queries = standard.apply(features, test_rows.iter().copied())?;
  let sets = orders.len() + 1;
  let per_solve = (MAX_SOLVE_COLUMNS / width).max(1);

  for first in (0..sets).step_by(per_solve) {
    cancel.check()?;

    let chunk: Vec<usize> = (first..sets.min(first + per_solve)).collect();

    // One target column per class (or one) per set: each set's labels on the train positions, centred.
    let columns: Vec<(Vec<f64>, f64)> = chunk
      .par_iter()
      .flat_map_iter(|&set| {
        let order = set.checked_sub(1).map(|b| orders[b].as_slice());
        let labels = labels_in_order(dense, order);
        let train: Vec<f64> = split.train.iter().map(|&at| labels[at]).collect();

        (0..width).map(move |class| target_column(dense, &train, class))
      })
      .collect();

    let means: Vec<f64> = columns.iter().map(|(_, mean)| *mean).collect();
    let tt: Vec<f64> = columns.into_iter().flat_map(|(column, _)| column).collect();
    let map = ridge_solve(&ft, &tt, n, PROBE_RIDGE)?;
    let mut out = vec![0.0; test_rows.len() * means.len()];

    gemm_abt(&queries, &map, dim, &mut out);

    for (offset, &set) in chunk.iter().enumerate() {
      for (query, &at) in split.test.iter().enumerate() {
        let fitted = &out[query * means.len() + offset * width..query * means.len() + (offset + 1) * width];
        let centres = &means[offset * width..(offset + 1) * width];

        predictions[set][at] = match dense {
          Dense::Classes(..) => as_f64(argmax(fitted, centres)),
          Dense::Values(_) => fitted[0] + centres[0],
        };
      }
    }
  }

  Ok(())
}

/// One centred target column over the train labels: the indicator of `class` for classes, the value itself for
/// values; with the mean it was centred on.
pub(super) fn target_column(dense: &Dense, train: &[f64], class: usize) -> (Vec<f64>, f64) {
  let raw: Vec<f64> = match dense {
    Dense::Classes(..) => train
      .iter()
      .map(|&code| {
        if code.to_bits() == as_f64(class).to_bits() {
          1.0
        } else {
          0.0
        }
      })
      .collect(),
    Dense::Values(_) => train.to_vec(),
  };
  let mean = raw.iter().sum::<f64>() / as_f64(raw.len());

  (raw.iter().map(|value| value - mean).collect(), mean)
}

/// The class whose score plus centre is highest; the lowest such class on a tie.
pub(super) fn argmax(scores: &[f64], centres: &[f64]) -> usize {
  let mut best = (0, f64::NEG_INFINITY);

  for (class, (score, centre)) in scores.iter().zip(centres).enumerate() {
    if score + centre > best.1 {
      best = (class, score + centre);
    }
  }

  best.0
}

/// The probe's metric of `predicted` against `truth` over every position.
pub(super) fn metric(dense: &Dense, truth: &[f64], predicted: &[f64]) -> f64 {
  let mut sums = Sums::new(dense);

  for (&actual, &guess) in truth.iter().zip(predicted) {
    sums.add(actual, guess, 1);
  }

  sums.value()
}
