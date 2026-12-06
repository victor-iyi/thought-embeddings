//! Permutation tests: a paired sign-flip test on per-query differences, and a label permutation of pooled 1-NN
//! retrieval.

use std::fmt;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::Cancel;

use super::{Stream, as_f64, mean};
use crate::score::gemm_abt;
use crate::{Embeddings, VerdictError};

/// Rows of the similarity matrix computed per task when finding nearest neighbours.
const NEIGHBOUR_BLOCK: usize = 64;

/// The stream that draws a subsample, apart from the permutation streams `0..permutations`.
const SUBSAMPLE_STREAM: u64 = u64::MAX;

/// The outcome of a permutation test.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PermutationTest {
  /// The statistic on the data as observed.
  pub observed: f64,
  /// The mean of the null statistics.
  pub null_mean: f64,
  /// Their standard deviation (population).
  pub null_sd: f64,
  /// `(1 + #{null >= observed}) / (permutations + 1)`.
  pub p: f64,
  /// The number of permutations.
  pub permutations: u32,
  /// The number of items tested.
  pub n: usize,
}

impl fmt::Display for PermutationTest {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(
      f,
      "observed {:.4} against a null of {:.4} +- {:.4} over {} permutations of {} items, p {:.4}",
      self.observed, self.null_mean, self.null_sd, self.permutations, self.n, self.p
    )
  }
}

/// Builds the outcome from the observed statistic and its null draws.
fn outcome(observed: f64, null: &[f64], n: usize) -> PermutationTest {
  let null_mean = mean(null);
  let null_sd = (null.iter().map(|value| (value - null_mean).powi(2)).sum::<f64>() / as_f64(null.len())).sqrt();
  let exceed = null.iter().filter(|&&value| value >= observed).count();

  PermutationTest {
    observed,
    null_mean,
    null_sd,
    p: (1.0 + as_f64(exceed)) / (as_f64(null.len()) + 1.0),
    permutations: u32::try_from(null.len()).unwrap_or(u32::MAX),
    n,
  }
}

/// A paired sign-flip test of whether the mean of per-query differences (score minus floor) is above 0: each
/// permutation flips the sign of each difference by a fair coin from its own stream.
///
/// # Errors
///
/// [`VerdictError::NotApplicable`] for no differences.
///
/// # Examples
///
/// ```
/// use the_verdict::sign_flip_test;
///
/// let test = sign_flip_test(&[0.2; 30], 999, 0)?;
///
/// assert_eq!(test.p, 1.0 / 1000.0, "no flip of a constant positive difference reaches the observed mean");
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn sign_flip_test(differences: &[f64], permutations: u32, seed: u64) -> Result<PermutationTest, VerdictError> {
  if differences.is_empty() {
    return Err(VerdictError::NotApplicable(
      "a sign-flip test needs at least one difference".into(),
    ));
  }

  let observed = mean(differences);
  let null: Vec<f64> = (0..permutations)
    .into_par_iter()
    .map(|permutation| {
      let mut stream = Stream::new(seed, u64::from(permutation));
      let sum: f64 = differences.iter().map(|&d| if stream.coin() { d } else { -d }).sum();

      sum / as_f64(differences.len())
    })
    .collect();

  Ok(outcome(observed, &null, differences.len()))
}

/// How a label permutation test runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LabelPermutation {
  /// The number of label permutations.
  pub permutations: u32,
  /// The seed of the subsample and of every permutation.
  pub seed: u64,
  /// The most items tested; above it a seeded subsample (sorted) is tested.
  pub max_n: usize,
}

impl Default for LabelPermutation {
  fn default() -> Self {
    Self {
      permutations: 500,
      seed: 0,
      max_n: 6000,
    }
  }
}

/// Whether pooled same-group 1-nearest-neighbour retrieval beats shuffled labels.
///
/// The observed statistic is the fraction of items whose nearest neighbour (cosine on unit rows, zero rows left at
/// zero, itself excluded, the first maximum winning, NaN never a neighbour) shares its group. Neighbours are found
/// once; each permutation shuffles the group labels against them. Above [`LabelPermutation::max_n`] items a seeded
/// subsample is tested instead, sorted back into row order; [`LabelPermutation::permutations`] label shuffles (500 by
/// default) each draw from their own stream, and the p-value counts the shuffles that reach the observed agreement.
///
/// # Errors
///
/// [`VerdictError::NotApplicable`] for fewer than 4 items or no group with two members, [`VerdictError::Shape`]
/// when `groups` does not match the rows, and [`VerdictError::Cancelled`] when `cancel` is set.
///
/// # Examples
///
/// ```
/// use the_store::Cancel;
/// use the_verdict::{Embeddings, LabelPermutation, label_permutation_test};
///
/// // Two tight pairs far apart: every neighbour is in its own group.
/// let embeddings = Embeddings::new(vec![1.0, 0.0, 1.0, 0.1, 0.0, 1.0, 0.1, 1.0], 2)?;
/// let test = label_permutation_test(&embeddings, &[1, 1, 2, 2], &LabelPermutation::default(), &Cancel::new())?;
///
/// assert_eq!(test.observed, 1.0);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn label_permutation_test(
  embeddings: &Embeddings,
  groups: &[u64],
  options: &LabelPermutation,
  cancel: &Cancel,
) -> Result<PermutationTest, VerdictError> {
  if groups.len() != embeddings.len() {
    return Err(VerdictError::Shape(format!(
      "{} groups for {} rows",
      groups.len(),
      embeddings.len()
    )));
  }

  if embeddings.len() < 4 {
    return Err(VerdictError::NotApplicable(
      "a label permutation test needs at least 4 items".into(),
    ));
  }

  let (embeddings, groups) = subsample(embeddings, groups, options)?;
  let n = groups.len();

  let mut sorted = groups.clone();
  sorted.sort_unstable();

  if sorted.windows(2).all(|pair| pair[0] != pair[1]) {
    return Err(VerdictError::NotApplicable("no group has two members".into()));
  }

  let neighbours = nearest_neighbours(&embeddings.normalised(0.0), cancel)?;
  let agreement = |labels: &[u64]| {
    let same = neighbours
      .iter()
      .enumerate()
      .filter(|&(item, &neighbour)| labels[neighbour] == labels[item])
      .count();

    as_f64(same) / as_f64(n)
  };

  let observed = agreement(&groups);

  if cancel.is_cancelled() {
    return Err(VerdictError::Cancelled);
  }

  let null: Vec<f64> = (0..options.permutations)
    .into_par_iter()
    .map(|permutation| {
      let mut labels = groups.clone();
      let mut stream = Stream::new(options.seed, u64::from(permutation));

      // Fisher-Yates, from the last position down.
      for last in (1..n).rev() {
        labels.swap(last, stream.index(last + 1));
      }

      agreement(&labels)
    })
    .collect();

  Ok(outcome(observed, &null, n))
}

/// The items tested: all of them, or a sorted seeded subsample of `max_n`.
fn subsample(
  embeddings: &Embeddings,
  groups: &[u64],
  options: &LabelPermutation,
) -> Result<(Embeddings, Vec<u64>), VerdictError> {
  let n = groups.len();

  if n <= options.max_n {
    return Ok((embeddings.clone(), groups.to_vec()));
  }

  // A partial Fisher-Yates shuffle draws `max_n` distinct items.
  let mut order: Vec<usize> = (0..n).collect();
  let mut stream = Stream::new(options.seed, SUBSAMPLE_STREAM);

  for first in 0..options.max_n {
    let pick = first + stream.index(n - first);
    order.swap(first, pick);
  }

  let mut keep = order[..options.max_n].to_vec();
  keep.sort_unstable();

  let kept_groups = keep.iter().map(|&row| groups[row]).collect();

  Ok((embeddings.gather(keep)?, kept_groups))
}

/// Each row's nearest other row by dot product (rows are unit or zero), the first maximum winning.
fn nearest_neighbours(unit: &Embeddings, cancel: &Cancel) -> Result<Vec<usize>, VerdictError> {
  let n = unit.len();
  let dim = unit.dim();
  let blocks: Vec<usize> = (0..n).step_by(NEIGHBOUR_BLOCK).collect();

  let found: Vec<Option<Vec<usize>>> = blocks
    .par_iter()
    .map(|&start| {
      if cancel.is_cancelled() {
        return None;
      }

      let end = (start + NEIGHBOUR_BLOCK).min(n);
      let mut similarities = vec![0.0; (end - start) * n];
      gemm_abt(
        &unit.as_slice()[start * dim..end * dim],
        unit.as_slice(),
        dim,
        &mut similarities,
      );

      Some(
        similarities
          .chunks_exact(n)
          .enumerate()
          .map(|(offset, row)| {
            let item = start + offset;
            let mut best = (0, f64::NEG_INFINITY);

            for (other, &similarity) in row.iter().enumerate() {
              if other != item && similarity > best.1 {
                best = (other, similarity);
              }
            }

            // Every similarity was NaN or -inf: take the first other item, as an argmax over -inf would.
            if best.1 == f64::NEG_INFINITY {
              best.0 = usize::from(item == 0);
            }

            best.0
          })
          .collect(),
      )
    })
    .collect();

  found
    .into_iter()
    .collect::<Option<Vec<_>>>()
    .map(|blocks| blocks.concat())
    .ok_or(VerdictError::Cancelled)
}
