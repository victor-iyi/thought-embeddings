//! Layer normalisation over the last axis.

use super::{Counter, real};

/// Layer normalisation of each row of `width` values, over that row alone (the last axis).
///
/// `y = (x - mean) / sqrt(var + eps) * gamma + beta`, where `mean` and `var` are the row's mean and its biased
/// variance (divided by `width`, not `width - 1`), and `eps` sits inside the square root: PyTorch's and Burn's
/// `LayerNorm`. `gamma` and `beta` are `[width]`; `x` and the result are `[rows, width]`. It counts one element
/// operation per value written.
///
/// # Panics
///
/// If `width` is zero, `x` is not a whole number of rows, or `gamma` or `beta` is not `width` long.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::{Counter, layer_norm};
///
/// let mut count = Counter::default();
/// // Mean 2.5, biased variance 1.25, plus eps 1 is 2.25, whose root is 1.5.
/// let y = layer_norm(&[1.0, 2.0, 3.0, 4.0], 4, &[1.0; 4], &[0.0; 4], 1.0, &mut count);
///
/// assert_eq!(y, [-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0]);
/// assert_eq!(count.elementwise, 4);
/// ```
#[must_use]
pub fn layer_norm(x: &[f64], width: usize, gamma: &[f64], beta: &[f64], eps: f64, count: &mut Counter) -> Vec<f64> {
  assert!(
    width > 0 && x.len().is_multiple_of(width),
    "x holds {} values, not whole rows of {width}",
    x.len()
  );
  assert_eq!(gamma.len(), width, "gamma length against the width");
  assert_eq!(beta.len(), width, "beta length against the width");

  let mut y = Vec::with_capacity(x.len());

  // Sequential on purpose: a reference is read, not raced.
  for row in x.chunks_exact(width) {
    let mean = row.iter().sum::<f64>() / real(width);
    let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / real(width);
    let root = (var + eps).sqrt();

    y.extend(
      row
        .iter()
        .zip(gamma)
        .zip(beta)
        .map(|((v, g), b)| (v - mean) / root * g + b),
    );
  }

  count.element(x.len());

  y
}
