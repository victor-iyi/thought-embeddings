//! The eigenvalues and eigenvectors of a symmetric matrix, and the inverse square root of a positive semi-definite
//! one, by the cyclic Jacobi eigenvalue method: exact to rounding, sequential (so the same bits on every machine), and
//! fast at the sizes channels come in.

/// Sweeps after which the method stops even if not converged; real covariances converge in under 15.
const MAX_SWEEPS: usize = 100;

// Directions with eigenvalues this far below the largest carry no signal (a channel that reads zero, rank lost to a
// reference); inverting them would blow rounding noise up, so they are dropped instead.
/// Eigenvalues at or below this share of the largest are treated as zero.
const RELATIVE_FLOOR: f64 = 1e-12;

/// The eigenvalues and eigenvectors of the symmetric `n x n` row-major `matrix`: `(values, vectors)`, eigenvector
/// `k` being column `k` of `vectors` (row-major), the values in no particular order.
///
/// # Examples
///
/// ```
/// let (values, vectors) = the_view::symmetric_eigen(&[2.0, 1.0, 1.0, 2.0], 2);
/// let mut sorted = values.clone();
/// sorted.sort_by(f64::total_cmp);
///
/// assert!((sorted[0] - 1.0).abs() < 1e-12 && (sorted[1] - 3.0).abs() < 1e-12, "{values:?}");
/// assert!((vectors[0].abs() - 0.5_f64.sqrt()).abs() < 1e-12, "{vectors:?}");
/// ```
#[must_use]
#[expect(
  clippy::many_single_char_names,
  reason = "the rotation's textbook names: a, v, n, t, c, s"
)]
pub fn symmetric_eigen(matrix: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
  let mut a = matrix.to_vec();
  let mut v = vec![0.0; n * n];

  for i in 0..n {
    v[i * n + i] = 1.0;
  }

  let norm: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();

  for _ in 0..MAX_SWEEPS {
    let off: f64 = (0..n)
      .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
      .map(|(i, j)| a[i * n + j] * a[i * n + j])
      .sum::<f64>()
      .sqrt();

    if off <= f64::EPSILON * norm || off == 0.0 {
      break;
    }

    for p in 0..n {
      for q in p + 1..n {
        let apq = a[p * n + q];

        if apq == 0.0 {
          continue;
        }

        let (app, aqq) = (a[p * n + p], a[q * n + q]);
        let theta = (aqq - app) / (2.0 * apq);
        // The smaller rotation angle; `signum` of zero is one, so equal diagonals rotate by 45 degrees.
        let t = theta.signum() / (theta.abs() + theta.hypot(1.0));
        let c = 1.0 / t.hypot(1.0);
        let s = t * c;

        // Rotate rows and columns p and q of `a`, keeping it symmetric.
        for k in 0..n {
          let (akp, akq) = (a[k * n + p], a[k * n + q]);
          a[k * n + p] = c * akp - s * akq;
          a[k * n + q] = s * akp + c * akq;
        }

        for k in 0..n {
          let (apk, aqk) = (a[p * n + k], a[q * n + k]);
          a[p * n + k] = c * apk - s * aqk;
          a[q * n + k] = s * apk + c * aqk;
        }

        for k in 0..n {
          let (vkp, vkq) = (v[k * n + p], v[k * n + q]);
          v[k * n + p] = c * vkp - s * vkq;
          v[k * n + q] = s * vkp + c * vkq;
        }
      }
    }
  }

  ((0..n).map(|i| a[i * n + i]).collect(), v)
}

/// `matrix^(-1/2)` for the symmetric positive semi-definite `n x n` row-major `matrix`, row-major.
///
/// Directions whose eigenvalue is at or below [`RELATIVE_FLOOR`] of the largest map to zero: the result is the
/// pseudo-inverse square root.
pub(crate) fn inverse_sqrt(matrix: &[f64], n: usize) -> Vec<f64> {
  let (values, vectors) = symmetric_eigen(matrix, n);
  let largest = values.iter().copied().fold(0.0_f64, f64::max);
  let floor = largest * RELATIVE_FLOOR;

  let weights: Vec<f64> = values
    .iter()
    .map(|&value| if value > floor { 1.0 / value.sqrt() } else { 0.0 })
    .collect();

  let mut out = vec![0.0; n * n];

  for i in 0..n {
    for j in i..n {
      let sum: f64 = (0..n)
        .map(|k| vectors[i * n + k] * vectors[j * n + k] * weights[k])
        .sum();
      (out[i * n + j], out[j * n + i]) = (sum, sum);
    }
  }

  out
}

#[cfg(test)]
mod tests {
  use super::*;

  /// `a b` for square row-major matrices of size `n`.
  fn product(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    (0..n * n)
      .map(|at| (0..n).map(|k| a[(at / n) * n + k] * b[k * n + at % n]).sum())
      .collect()
  }

  #[test]
  fn the_inverse_square_root_squared_inverts_a_covariance() {
    let n = 6;

    // A covariance: x x^T summed over a few rows, plus a ridge so it is full rank.
    let mut cov = vec![0.0; n * n];

    for r in 0..20_i32 {
      let row: Vec<f64> = (0..6_i32).map(|c| f64::from((r * 7 + c * 3) % 11 - 5 + c)).collect();

      for i in 0..n {
        for j in 0..n {
          cov[i * n + j] += row[i] * row[j];
        }
      }
    }

    for i in 0..n {
      cov[i * n + i] += 1.0;
    }

    let root = inverse_sqrt(&cov, n);
    let whitened = product(&product(&root, &cov, n), &root, n);

    for i in 0..n {
      for j in 0..n {
        let expected = if i == j { 1.0 } else { 0.0 };
        assert!(
          (whitened[i * n + j] - expected).abs() < 1e-9,
          "({i}, {j}) = {}",
          whitened[i * n + j]
        );
      }
    }
  }

  #[test]
  fn a_direction_without_variance_maps_to_zero() {
    // Channel 1 reads zero throughout.
    let cov = [4.0, 0.0, 0.0, 0.0];
    let root = inverse_sqrt(&cov, 2);

    assert_eq!(root, [0.5, 0.0, 0.0, 0.0]);
  }
}
