//! The design-only map `L`: an orthonormal basis of the constant and a fixed design, and its residual of one block.

use super::Residual;
use crate::VerdictError;

/// A design column whose norm falls below this share of its own once the earlier columns are projected out is a
/// combination of them, and the basis is refused.
const RANK_TOLERANCE: f64 = 1e-10;

/// An orthonormal basis of the constant and `residual`'s design columns, `stimuli x q` column-major (each column a
/// run of `stimuli` values), by Gram-Schmidt with one reorthogonalisation pass.
pub(super) fn orthonormal(residual: &Residual, stimuli: usize) -> Result<Vec<Vec<f64>>, VerdictError> {
  let mut columns = vec![vec![1.0; stimuli]];

  if let Residual::Design {
    name,
    basis,
    columns: width,
  } = residual
  {
    if basis.len() != stimuli * width {
      return Err(VerdictError::Shape(format!(
        "design basis {name}: {} values for {stimuli} stimuli x {width} columns",
        basis.len()
      )));
    }

    columns.extend((0..*width).map(|c| (0..stimuli).map(|i| basis[i * width + c]).collect()));
  }

  let mut done: Vec<Vec<f64>> = Vec::with_capacity(columns.len());

  for mut column in columns {
    let norm = dot(&column, &column).sqrt();

    for _ in 0..2 {
      for unit in &done {
        let along = dot(&column, unit);

        for (value, u) in column.iter_mut().zip(unit) {
          *value -= along * u;
        }
      }
    }

    let left = dot(&column, &column).sqrt();

    if left <= RANK_TOLERANCE * norm.max(f64::MIN_POSITIVE) {
      return Err(VerdictError::NotApplicable(
        "a design column is a combination of the constant and the columns before it".into(),
      ));
    }

    for value in &mut column {
      *value /= left;
    }

    done.push(column);
  }

  Ok(done)
}

/// `a . b`.
fn dot(a: &[f64], b: &[f64]) -> f64 {
  a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Maps one `stimuli x dim` block by `L = I - Q Q^T`, in place.
pub(super) fn project_out(block: &mut [f64], basis: &[Vec<f64>], stimuli: usize, dim: usize) {
  let mut along = vec![0.0; dim];

  for unit in basis {
    along.fill(0.0);

    for i in 0..stimuli {
      for (d, total) in along.iter_mut().enumerate() {
        *total += unit[i] * block[i * dim + d];
      }
    }

    for i in 0..stimuli {
      for (d, &total) in along.iter().enumerate() {
        block[i * dim + d] -= unit[i] * total;
      }
    }
  }
}
