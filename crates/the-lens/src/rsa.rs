//! Semantic structure: whether stimuli the target space holds apart are held apart by the brain space too, as the
//! rank correlation of the two dissimilarity matrices over stimuli (RSA), with a permutation p-value. It restates
//! decodability and is not one of the five properties.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::Cancel;
use the_verdict::{Stream, draw_sorted, gemm_abt};

use crate::space::Space;
use crate::{LensError, as_f64};

// 2 000 stimuli are two million pairs: every permutation is one pass over them.
/// The most stimuli an RSA compares; above it, a seeded draw of this many, in id order.
pub const MAX_RSA_STIMULI: usize = 2000;

/// Permutations of the stimulus labels behind the RSA's p-value.
pub const RSA_PERMUTATIONS: usize = 99;

/// The seed of the stimulus draw and the permutations.
const RSA_SEED: u64 = 0x25a;

/// What the semantic-structure read-out says of itself.
pub const RSA_CAPTION: &str = "restates decodability; cross-reader purity is not shown on locked presentation";

/// The target space's vectors: one row per content id, as the run's text encoder made them.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetVectors {
  /// The content ids, rising.
  pub ids: Vec<u64>,
  /// Values per row.
  pub dim: usize,
  /// The rows, row-major.
  pub vectors: Vec<f32>,
}

/// The RSA of a space's rows against the target space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rsa {
  /// The Spearman correlation of the two dissimilarity matrices' upper triangles.
  pub value: f64,
  /// What unrelated spaces score in expectation.
  pub chance: f64,
  /// `(1 + permutations at least as high) / (1 + permutations)`, permuting the stimuli of one matrix.
  pub p_permutation: f64,
  /// The stimuli compared.
  pub stimuli: usize,
  /// The rows averaged into them.
  pub rows: usize,
  /// The role of the rows.
  pub role: Option<String>,
  /// What the number rests on.
  pub basis: String,
  /// [`RSA_CAPTION`].
  pub caption: String,
}

/// The RSA of `rows` of `space` against `targets`: each stimulus's rows averaged over readers, compared by cosine
/// dissimilarity with the stimulus's target, over at most [`MAX_RSA_STIMULI`] stimuli that have a target.
///
/// # Errors
///
/// [`LensError::NotApplicable`] when fewer than three stimuli have a target; [`LensError::Cancelled`] when `cancel`
/// fires.
///
/// # Examples
///
/// ```
/// # use the_lens::rsa::{TargetVectors, rsa};
/// # use the_lens::space::Space;
/// # fn demo(space: &Space, targets: &TargetVectors) -> Result<(), the_lens::LensError> {
/// let rows = space.rows_of(Some("test"));
/// let found = rsa(space, &rows, Some("test"), targets, &the_store::Cancel::new())?;
/// assert!((-1.0..=1.0).contains(&found.value));
/// # Ok(())
/// # }
/// ```
pub fn rsa(
  space: &Space,
  rows: &[usize],
  role: Option<&str>,
  targets: &TargetVectors,
  cancel: &Cancel,
) -> Result<Rsa, LensError> {
  let labels = &space.labels;
  let mut stimuli: Vec<(u64, usize)> = rows
    .iter()
    .filter_map(|&row| {
      let id = labels.content_id(row);

      targets.ids.binary_search(&id).ok().map(|target| (id, target))
    })
    .collect();
  stimuli.sort_unstable();
  stimuli.dedup();
  let stimuli = drawn(stimuli);

  if stimuli.len() < 3 {
    return Err(LensError::NotApplicable(format!(
      "an RSA needs three stimuli with a target, found {}",
      stimuli.len()
    )));
  }

  cancel.check()?;

  // Each stimulus's mean row over its readers, in stimulus order.
  let dim = space.dim;
  let mut means = vec![0.0; stimuli.len() * dim];
  let mut counts = vec![0_usize; stimuli.len()];
  let mut used = 0;

  for &row in rows {
    if let Ok(at) = stimuli.binary_search_by_key(&labels.content_id(row), |&(id, _)| id) {
      for (slot, value) in means[at * dim..(at + 1) * dim].iter_mut().zip(space.gather(&[row])) {
        *slot += value;
      }

      counts[at] += 1;
      used += 1;
    }
  }

  for (mean, &count) in means.chunks_exact_mut(dim).zip(&counts) {
    for value in mean.iter_mut() {
      *value /= as_f64(count);
    }
  }

  let target_rows: Vec<f64> = stimuli
    .iter()
    .flat_map(|&(_, at)| {
      targets.vectors[at * targets.dim..(at + 1) * targets.dim]
        .iter()
        .map(|&value| f64::from(value))
    })
    .collect();

  let brain = ranks(&dissimilarities(&means, dim));
  let text = ranks(&dissimilarities(&target_rows, targets.dim));
  let count = stimuli.len();
  let value = correlation(&brain, &text, count, None);

  let permuted: Vec<f64> = (0..RSA_PERMUTATIONS as u64)
    .into_par_iter()
    .map(|b| {
      cancel.check()?;

      let mut order: Vec<usize> = (0..count).collect();
      let mut stream = Stream::new(RSA_SEED, 1 + b);

      for at in (1..count).rev() {
        order.swap(at, stream.index(at + 1));
      }

      Ok(correlation(&brain, &text, count, Some(&order)))
    })
    .collect::<Result<_, the_store::StoreError>>()?;

  let above = permuted.iter().filter(|&&other| other >= value).count();

  Ok(Rsa {
    value,
    chance: 0.0,
    p_permutation: as_f64(above + 1) / as_f64(RSA_PERMUTATIONS + 1),
    stimuli: count,
    rows: used,
    role: role.map(str::to_owned),
    basis: format!(
      "Spearman over {} stimulus pairs, cosine dissimilarity, each stimulus averaged over its readers; {RSA_PERMUTATIONS} \
       stimulus permutations",
      count * (count - 1) / 2
    ),
    caption: RSA_CAPTION.to_owned(),
  })
}

/// `stimuli` when they fit [`MAX_RSA_STIMULI`], else a seeded draw of that many, in id order.
fn drawn(stimuli: Vec<(u64, usize)>) -> Vec<(u64, usize)> {
  draw_sorted(stimuli, MAX_RSA_STIMULI, RSA_SEED)
}

/// The upper triangle (row-major, `i < j`) of the cosine dissimilarity of `rows` (each `dim` values).
fn dissimilarities(rows: &[f64], dim: usize) -> Vec<f64> {
  let count = rows.len() / dim;
  let unit: Vec<f64> = rows
    .chunks_exact(dim)
    .flat_map(|row| {
      let norm = row
        .iter()
        .map(|value| value * value)
        .sum::<f64>()
        .sqrt()
        .max(f64::MIN_POSITIVE);

      row.iter().map(move |value| value / norm)
    })
    .collect();
  let mut cosine = vec![0.0; count * count];

  gemm_abt(&unit, &unit, dim, &mut cosine);

  (0..count)
    .flat_map(|i| (i + 1..count).map(move |j| (i, j)))
    .map(|(i, j)| 1.0 - cosine[i * count + j])
    .collect()
}

/// Ranks of `values` (1 for the smallest), ties given their mean rank.
fn ranks(values: &[f64]) -> Vec<f64> {
  let mut order: Vec<usize> = (0..values.len()).collect();
  order.par_sort_by(|&a, &b| values[a].total_cmp(&values[b]).then(a.cmp(&b)));

  let mut ranked = vec![0.0; values.len()];
  let mut start = 0;

  while start < order.len() {
    let mut end = start + 1;

    while end < order.len() && values[order[end]].total_cmp(&values[order[start]]).is_eq() {
      end += 1;
    }

    let mean = as_f64(start + end + 1) / 2.0;

    for &at in &order[start..end] {
      ranked[at] = mean;
    }

    start = end;
  }

  ranked
}

/// The index of pair `(i, j)`, `i < j`, in an upper triangle of `count`.
const fn pair(i: usize, j: usize, count: usize) -> usize {
  i * count - i * (i + 1) / 2 + (j - i - 1)
}

/// The Pearson correlation of the two ranked triangles, the second read through `order` (stimulus `i` of the first
/// against stimulus `order[i]` of the second) when given. Sums run in pair order.
fn correlation(first: &[f64], second: &[f64], count: usize, order: Option<&[usize]>) -> f64 {
  let n = as_f64(first.len());
  let at = |i: usize, j: usize| {
    let (a, b) = order.map_or((i, j), |order| (order[i], order[j]));

    second[pair(a.min(b), a.max(b), count)]
  };

  let (mut first_sum, mut second_sum, mut first_squares, mut second_squares, mut products) = (0.0, 0.0, 0.0, 0.0, 0.0);

  for i in 0..count {
    for j in i + 1..count {
      let (a, b) = (first[pair(i, j, count)], at(i, j));

      first_sum += a;
      second_sum += b;
      first_squares += a * a;
      second_squares += b * b;
      products += a * b;
    }
  }

  let covariance = products - first_sum * second_sum / n;
  let spread = ((first_squares - first_sum * first_sum / n) * (second_squares - second_sum * second_sum / n)).sqrt();

  if spread > 0.0 { covariance / spread } else { 0.0 }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn pairs_number_the_upper_triangle_in_row_order() {
    let count = 4;
    let numbered: Vec<usize> = (0..count)
      .flat_map(|i| (i + 1..count).map(move |j| pair(i, j, count)))
      .collect();

    assert_eq!(numbered, (0..6).collect::<Vec<_>>());
  }

  #[test]
  fn ranks_give_ties_their_mean_rank() {
    assert_eq!(ranks(&[3.0, 1.0, 3.0, 2.0]), [3.5, 1.0, 3.5, 2.0]);
  }

  #[test]
  fn a_triangle_correlates_one_with_itself_and_less_under_a_permutation() {
    let values = ranks(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    assert!((correlation(&values, &values, 4, None) - 1.0).abs() < 1e-12);
    assert!(correlation(&values, &values, 4, Some(&[3, 2, 1, 0])) < 1.0);
  }
}
