//! Exact principal components of a set of rows: the covariance from the dense product, its top directions by
//! orthogonal iteration to rounding, each with a fixed sign.

use rayon::prelude::*;
use the_verdict::{Stream, gemm_abt};

use crate::{LensError, as_f64};

/// The directions a projection keeps.
pub const COMPONENTS: usize = 3;

// Iterating more directions than are kept makes the kept ones converge at the ratio of the first dropped eigenvalue to
// the third, not of the fourth to the third: a handful of extra columns costs little and spares hundreds of rounds.
/// Directions iterated together.
pub const BLOCK: usize = 8;

// A block of 4 096 rows of 1 024 values is 32 MB of f64 scratch, however many rows the PCA reads.
/// Rows centred at once when forming the covariance and when projecting.
const BLOCK_ROWS: usize = 4096;

/// Rounds of orthogonal iteration after which the directions are taken as they are.
pub const MAX_ROUNDS: usize = 2000;

/// The change of a kept direction (one minus its cosine with the round before) below which it has converged.
pub const CONVERGED: f64 = 1e-15;

/// The seed of the starting directions.
const START_SEED: u64 = 0x9ca;

/// Principal components fitted on rows: their mean, the kept directions and the share of variance each explains.
#[derive(Clone, Debug, PartialEq)]
pub struct Pca {
  /// The rows' mean.
  pub mean: Vec<f64>,
  /// [`COMPONENTS`] directions of the rows' width each, row-major; each has its largest loading positive.
  pub directions: Vec<f64>,
  /// Each direction's variance over the total variance; 0 for a direction the rows do not span.
  pub explained: [f64; COMPONENTS],
  /// Rounds of orthogonal iteration run.
  pub rounds: usize,
}

impl Pca {
  /// Fits the principal components of `rows` (each `dim` values, row-major).
  ///
  /// The covariance is formed once from the dense product; its top directions are found by orthogonal iteration
  /// on a block of [`BLOCK`] seeded directions, re-orthonormalised each round, until every kept direction moves by
  /// less than [`CONVERGED`] or [`MAX_ROUNDS`] pass. Each direction's sign makes its largest loading positive, so a
  /// rerun, on any number of threads, gives the same bits.
  ///
  /// # Errors
  ///
  /// [`LensError::NotApplicable`] for no rows, a width of 0, or rows that are not whole.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_lens::projection::Pca;
  ///
  /// // Four points on the axes: the first axis spreads 3, the second 1, the third not at all.
  /// let rows = [3.0, 0.0, 0.0, -3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0];
  /// let pca = Pca::fit(&rows, 3)?;
  ///
  /// assert!((pca.explained[0] - 0.9).abs() < 1e-12 && (pca.explained[1] - 0.1).abs() < 1e-12);
  /// assert!((pca.directions[0] - 1.0).abs() < 1e-12, "the first direction is the first axis, sign positive");
  /// assert_eq!(pca.project(&[3.0, 0.0, 0.0], 3)[0], 3.0);
  /// # Ok::<(), the_lens::LensError>(())
  /// ```
  pub fn fit(rows: &[f64], dim: usize) -> Result<Self, LensError> {
    if dim == 0 || rows.is_empty() || !rows.len().is_multiple_of(dim) {
      return Err(LensError::NotApplicable(format!(
        "a PCA needs whole rows of a positive width: {} values of width {dim}",
        rows.len()
      )));
    }

    let count = rows.len() / dim;
    let mean = column_means(rows, dim);
    let covariance = covariance(rows, &mean, dim, count);
    let total: f64 = (0..dim).map(|at| covariance[at * dim + at]).sum();
    let width = BLOCK.min(dim).max(COMPONENTS.min(dim));
    let (block, rounds) = iterate(&covariance, dim, width);

    let mut directions = vec![0.0; COMPONENTS * dim];
    let mut explained = [0.0; COMPONENTS];

    for (component, slot) in directions.chunks_exact_mut(dim).enumerate().take(width) {
      let mut direction = block[component * dim..(component + 1) * dim].to_vec();
      signed(&mut direction);

      let variance = quadratic(&covariance, &direction, dim);
      explained[component] = if total > 0.0 { (variance / total).max(0.0) } else { 0.0 };
      slot.copy_from_slice(&direction);
    }

    Ok(Self {
      mean,
      directions,
      explained,
      rounds,
    })
  }

  /// `rows` (each `dim` values) in the components' coordinates: [`COMPONENTS`] values per row, row-major.
  ///
  /// # Panics
  ///
  /// When `dim` is not the fitted width or `rows` is not whole rows of it.
  ///
  /// # Examples
  ///
  /// See [`Pca::fit`].
  #[must_use]
  pub fn project(&self, rows: &[f64], dim: usize) -> Vec<f64> {
    assert_eq!(dim, self.mean.len(), "rows of the fitted width");

    let mut out = vec![0.0; rows.len() / dim * COMPONENTS];

    // Each block of rows is centred into its own scratch and multiplied once, so no centred copy of every row exists.
    rows
      .par_chunks(BLOCK_ROWS * dim)
      .zip(out.par_chunks_mut(BLOCK_ROWS * COMPONENTS))
      .for_each(|(block, slot)| {
        let centred: Vec<f64> = block
          .chunks_exact(dim)
          .flat_map(|row| row.iter().zip(&self.mean).map(|(value, mean)| value - mean))
          .collect();

        gemm_abt(&centred, &self.directions, dim, slot);
      });

    out
  }
}

/// The mean of each column, summed in row order.
fn column_means(rows: &[f64], dim: usize) -> Vec<f64> {
  let count = rows.len() / dim;

  (0..dim)
    .into_par_iter()
    .map(|column| rows.iter().skip(column).step_by(dim).sum::<f64>() / as_f64(count))
    .collect()
}

/// The population covariance of `rows`: the centred rows' transposed product with itself over the count, summed
/// block by block in row order.
fn covariance(rows: &[f64], mean: &[f64], dim: usize, count: usize) -> Vec<f64> {
  let mut product = vec![0.0; dim * dim];
  let mut partial = vec![0.0; dim * dim];

  // Blocks run in row order so the sum's bits do not depend on the thread count; each block's product is parallel.
  for block in rows.chunks(BLOCK_ROWS * dim) {
    let height = block.len() / dim;

    // Columns of the block's centred rows, so one product forms every pair's sum over the block's rows.
    let columns: Vec<f64> = (0..dim)
      .into_par_iter()
      .flat_map_iter(|column| (0..height).map(move |row| block[row * dim + column] - mean[column]))
      .collect();

    gemm_abt(&columns, &columns, height, &mut partial);

    for (total, value) in product.iter_mut().zip(&partial) {
      *total += value;
    }
  }

  let scale = 1.0 / as_f64(count);

  product.iter().map(|value| value * scale).collect()
}

/// Orthogonal iteration of `width` seeded directions under the symmetric `dim x dim` `matrix`: the directions as
/// `width` rows of `dim`, strongest first, and the rounds run.
fn iterate(matrix: &[f64], dim: usize, width: usize) -> (Vec<f64>, usize) {
  let mut stream = Stream::new(START_SEED, 0);
  let mut block: Vec<f64> = (0..width * dim).map(|_| stream.unit() - 0.5).collect();
  orthonormalise(&mut block, dim);

  let kept = COMPONENTS.min(width);
  let mut next = vec![0.0; width * dim];

  for round in 1..=MAX_ROUNDS {
    // `matrix` is symmetric, so each direction times it is the product of the direction's row with its rows.
    gemm_abt(&block, matrix, dim, &mut next);
    orthonormalise(&mut next, dim);

    let moved = (0..kept)
      .map(|at| {
        let cosine: f64 = block[at * dim..(at + 1) * dim]
          .iter()
          .zip(&next[at * dim..(at + 1) * dim])
          .map(|(old, new)| old * new)
          .sum();

        1.0 - cosine.abs()
      })
      .fold(0.0, f64::max);

    std::mem::swap(&mut block, &mut next);

    if moved < CONVERGED {
      return (block, round);
    }
  }

  (block, MAX_ROUNDS)
}

/// Orthonormalises the rows of `block` (each `dim` values) in order by modified Gram-Schmidt, twice for rounding; a
/// row left without length (the rows span less than the block) becomes the first axis not yet spanned.
fn orthonormalise(block: &mut [f64], dim: usize) {
  let rows = block.len() / dim;

  for row in 0..rows {
    for _ in 0..2 {
      for earlier in 0..row {
        let (done, rest) = block.split_at_mut(row * dim);
        let basis = &done[earlier * dim..(earlier + 1) * dim];
        let current = &mut rest[..dim];
        let along: f64 = basis.iter().zip(current.iter()).map(|(a, b)| a * b).sum();

        for (value, base) in current.iter_mut().zip(basis) {
          *value -= along * base;
        }
      }
    }

    let norm = block[row * dim..(row + 1) * dim]
      .iter()
      .map(|value| value * value)
      .sum::<f64>()
      .sqrt();

    if norm > f64::EPSILON {
      block[row * dim..(row + 1) * dim]
        .iter_mut()
        .for_each(|value| *value /= norm);
    } else {
      unit_outside(block, row, dim);
    }
  }
}

/// Sets row `row` of `block` to the first axis that the rows before it leave a component of, orthonormalised.
fn unit_outside(block: &mut [f64], row: usize, dim: usize) {
  for axis in 0..dim {
    let mut candidate = vec![0.0; dim];
    candidate[axis] = 1.0;

    for earlier in 0..row {
      let basis = &block[earlier * dim..(earlier + 1) * dim];
      let along = basis[axis];

      for (value, base) in candidate.iter_mut().zip(basis) {
        *value -= along * base;
      }
    }

    let norm = candidate.iter().map(|value| value * value).sum::<f64>().sqrt();

    if norm > 0.5 {
      for (slot, value) in block[row * dim..(row + 1) * dim].iter_mut().zip(&candidate) {
        *slot = value / norm;
      }

      return;
    }
  }
}

/// Flips `direction` so its largest loading (by magnitude, the first on a tie) is positive.
fn signed(direction: &mut [f64]) {
  let largest = direction.iter().copied().fold(
    0.0_f64,
    |best, value| if value.abs() > best.abs() { value } else { best },
  );

  if largest < 0.0 {
    for value in direction.iter_mut() {
      *value = -*value;
    }
  }
}

/// `v^T M v` for the symmetric `dim x dim` `matrix`.
fn quadratic(matrix: &[f64], vector: &[f64], dim: usize) -> f64 {
  (0..dim)
    .map(|row| {
      vector[row]
        * (0..dim)
          .map(|column| matrix[row * dim + column] * vector[column])
          .sum::<f64>()
    })
    .sum()
}
