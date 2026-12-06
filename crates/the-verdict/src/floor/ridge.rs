//! The ridge solve behind the features-to-text floor and the length probe: both products from the crate's one dense
//! product, and a Cholesky factorisation with its two substitutions written here, every sum in a fixed order.

use rayon::prelude::*;

use crate::score::gemm_abt;
use crate::{Embeddings, VerdictError};

// Rows below the column being factorised are split into tasks of at least this many, so a small system is not cut
// into tasks of a few multiply-adds each.
/// The fewest rows of the factor one task updates.
const ROWS_PER_TASK: usize = 16;

/// The ridge map from `features` (n rows of p) to `targets` (n rows of d): `W = (F^T F + ridge I)^-1 F^T T`, as p
/// rows of d.
///
/// No value depends on the number of threads: the products sum each entry in an order fixed by n, and the
/// factorisation and substitutions in row order.
///
/// # Errors
///
/// [`VerdictError::Shape`] when the two tables have different row counts or no rows, or the system is not positive
/// definite (a ridge of 0 on features that do not span their dimensions).
///
/// # Examples
///
/// ```
/// use the_verdict::{Embeddings, ridge_map};
///
/// // F^T F + I is [[3, 1], [1, 3]] and F^T T is [4, 5], so W is [7/8, 11/8].
/// let features = Embeddings::new(vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0], 2)?;
/// let targets = Embeddings::new(vec![1.0, 2.0, 3.0], 1)?;
///
/// let map = ridge_map(&features, &targets, 1.0)?;
///
/// // Square roots and divisions of small numbers: within a few units in the last place.
/// assert!((map.row(0)[0] - 0.875).abs() < 1e-12 && (map.row(1)[0] - 1.375).abs() < 1e-12);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn ridge_map(features: &Embeddings, targets: &Embeddings, ridge: f64) -> Result<Embeddings, VerdictError> {
  let n = features.len();

  if n != targets.len() {
    return Err(VerdictError::Shape(format!(
      "{n} feature rows for {} target rows",
      targets.len()
    )));
  }

  let ft = transposed(features.as_slice(), n, features.dim());
  let tt = transposed(targets.as_slice(), n, targets.dim());
  let map = ridge_solve(&ft, &tt, n, ridge)?;

  Embeddings::new(transposed(&map, targets.dim(), features.dim()), targets.dim())
}

/// `W^T` of the ridge system `(F^T F + ridge I) W = F^T T`, from `ft` (F^T: p rows of n) and `tt` (T^T: d rows of
/// n): d rows of p.
///
/// # Errors
///
/// [`VerdictError::Shape`] when n is 0, either input is not whole rows of n, or the system is not positive definite.
pub(crate) fn ridge_solve(ft: &[f64], tt: &[f64], n: usize, ridge: f64) -> Result<Vec<f64>, VerdictError> {
  if n == 0 || !ft.len().is_multiple_of(n) || !tt.len().is_multiple_of(n) {
    return Err(VerdictError::Shape(format!(
      "a ridge fit needs whole rows of {n} samples, given {} and {} values",
      ft.len(),
      tt.len()
    )));
  }

  let (p, d) = (ft.len() / n, tt.len() / n);
  let mut factor = vec![0.0; p * p];
  let mut cross = vec![0.0; p * d];

  gemm_abt(ft, ft, n, &mut factor);
  gemm_abt(ft, tt, n, &mut cross);

  solve_moments(factor, &cross, p, ridge)
}

/// `W^T` of the ridge system `(G + ridge I) W = C` from its moments, accumulated by the caller: `gram` (`G = F^T F`,
/// p x p row-major) and `cross` (`C = F^T T`, p rows of d). Returns d rows of p, so `F W` is `gemm_abt(F, W^T)`.
///
/// A caller with more rows than fit in memory sums the moments over chunks of rows and solves once per ridge.
///
/// # Errors
///
/// [`VerdictError::Shape`] when `gram` is not p x p, `cross` not whole rows of p, or the system is not positive
/// definite.
///
/// # Examples
///
/// ```
/// use the_verdict::ridge_from_moments;
///
/// // F^T F + I is [[3, 1], [1, 3]] and F^T T is [4, 5], as in `ridge_map`'s example: W is [7/8, 11/8].
/// let map = ridge_from_moments(vec![2.0, 1.0, 1.0, 2.0], &[4.0, 5.0], 2, 1.0)?;
///
/// assert!((map[0] - 0.875).abs() < 1e-12 && (map[1] - 1.375).abs() < 1e-12);
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn ridge_from_moments(gram: Vec<f64>, cross: &[f64], p: usize, ridge: f64) -> Result<Vec<f64>, VerdictError> {
  if p == 0 || gram.len() != p * p || !cross.len().is_multiple_of(p) {
    return Err(VerdictError::Shape(format!(
      "ridge moments of {} and {} values are not a {p} x {p} gram and rows of {p}",
      gram.len(),
      cross.len()
    )));
  }

  solve_moments(gram, cross, p, ridge)
}

/// [`ridge_from_moments`] on moments already checked.
///
/// # Errors
///
/// [`VerdictError::Shape`] when the system is not positive definite.
fn solve_moments(mut factor: Vec<f64>, cross: &[f64], p: usize, ridge: f64) -> Result<Vec<f64>, VerdictError> {
  let d = cross.len() / p;

  for at in 0..p {
    factor[at * p + at] += ridge;
  }

  cholesky(&mut factor, p)?;

  // Each target column is its own pair of substitutions against the one factor: independent, collected in order.
  let solved: Vec<Vec<f64>> = (0..d)
    .into_par_iter()
    .map(|column| {
      let aim: Vec<f64> = (0..p).map(|row| cross[row * d + column]).collect();

      substitute(&factor, p, aim)
    })
    .collect();

  Ok(solved.concat())
}

/// `values` (rows of `columns`, row-major) transposed: `columns` rows of `rows`.
pub(crate) fn transposed(values: &[f64], rows: usize, columns: usize) -> Vec<f64> {
  (0..columns)
    .into_par_iter()
    .flat_map_iter(|column| (0..rows).map(move |row| values[row * columns + column]))
    .collect()
}

/// Factorises the symmetric `p x p` matrix `a` in place into its lower Cholesky factor `L` (`a = L L^T`); the upper
/// triangle is left as it was and never read.
///
/// # Errors
///
/// [`VerdictError::Shape`] when a pivot is not positive: the matrix is not positive definite.
fn cholesky(a: &mut [f64], p: usize) -> Result<(), VerdictError> {
  // Column by column: each column needs every column before it, so the columns stay in order; the rows below a
  // column's pivot are independent and are updated in parallel.
  for column in 0..p {
    let (done, below) = a.split_at_mut((column + 1) * p);
    let pivot_row = &mut done[column * p..];

    let mut pivot = pivot_row[column];

    for &value in &pivot_row[..column] {
      pivot -= value * value;
    }

    if pivot.is_nan() || pivot <= 0.0 {
      return Err(VerdictError::Shape(format!(
        "the ridge system is not positive definite (pivot {pivot} at column {column})"
      )));
    }

    let root = pivot.sqrt();
    pivot_row[column] = root;

    let pivot_row = &pivot_row[..column];

    below.par_chunks_mut(p).with_min_len(ROWS_PER_TASK).for_each(|row| {
      let mut value = row[column];

      for (&own, &pivot) in row[..column].iter().zip(pivot_row) {
        value -= own * pivot;
      }

      row[column] = value / root;
    });
  }

  Ok(())
}

/// Solves `L L^T x = b` for one right-hand side `b`, by forward then back substitution against the lower factor
/// `factor` of a `p x p` system; sums run in row order.
fn substitute(factor: &[f64], p: usize, mut b: Vec<f64>) -> Vec<f64> {
  // Forward: L y = b, y overwriting b.
  for row in 0..p {
    let mut value = b[row];

    for (&weight, &solved) in factor[row * p..row * p + row].iter().zip(&b[..row]) {
      value -= weight * solved;
    }

    b[row] = value / factor[row * p + row];
  }

  // Back: L^T x = y, x overwriting y; L^T's row `row` is L's column `row`.
  for row in (0..p).rev() {
    let mut value = b[row];

    for k in row + 1..p {
      value -= factor[k * p + row] * b[k];
    }

    b[row] = value / factor[row * p + row];
  }

  b
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_factor_times_its_transpose_is_the_matrix_it_came_from() -> Result<(), VerdictError> {
    let matrix = [4.0, 2.0, 0.6, 2.0, 5.0, 1.5, 0.6, 1.5, 3.0];
    let mut factor = matrix;

    cholesky(&mut factor, 3)?;

    for row in 0..3 {
      for column in 0..=row {
        let product: f64 = (0..=column).map(|k| factor[row * 3 + k] * factor[column * 3 + k]).sum();

        // Three multiply-adds of values below 6 each: rounding stays within a few units of 1e-15.
        assert!(
          (product - matrix[row * 3 + column]).abs() < 1e-12,
          "({row}, {column}): {product}"
        );
      }
    }

    Ok(())
  }

  #[test]
  fn a_system_that_is_not_positive_definite_is_refused() {
    let mut singular = [1.0, 1.0, 1.0, 1.0];

    assert!(matches!(cholesky(&mut singular, 2), Err(VerdictError::Shape(_))));
  }
}
