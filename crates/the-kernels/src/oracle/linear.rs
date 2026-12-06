//! The affine map `y = x W^T + b`.

use super::{Counter, dot};

/// The affine map of `rows` rows: `y[r, o] = sum_i x[r, i] weight[o, i] + bias[o]`.
///
/// `x` is `[rows, in]` and `weight` is `[out, in]`, PyTorch's layout (Burn stores the transpose, `[in, out]`); `in`
/// is `x.len() / rows` and `out` is `weight.len() / in`. The result is `[rows, out]`. It counts `rows * in * out`
/// multiply-adds; the bias adds nothing to the count.
///
/// # Panics
///
/// If `x` is not a whole number of rows, `weight` not a whole number of input-wide rows, or `bias` not `out` long.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::{Counter, linear};
///
/// let mut count = Counter::default();
/// // One row [1, 2] through two outputs: [1, 2] . [1, 0] + 10 and [1, 2] . [0, 1] + 20.
/// let y = linear(&[1.0, 2.0], 1, &[1.0, 0.0, 0.0, 1.0], Some(&[10.0, 20.0]), &mut count);
///
/// assert_eq!(y, [11.0, 22.0]);
/// assert_eq!(count.macs, 4);
/// ```
#[must_use]
pub fn linear(x: &[f64], rows: usize, weight: &[f64], bias: Option<&[f64]>, count: &mut Counter) -> Vec<f64> {
  if rows == 0 {
    return Vec::new();
  }

  assert_eq!(
    x.len() % rows,
    0,
    "x holds {} values, not a whole number of {rows} rows",
    x.len()
  );

  let width = x.len() / rows;

  assert!(
    width > 0 && weight.len().is_multiple_of(width),
    "weight holds {} values for inputs {width} wide",
    weight.len()
  );

  let out = weight.len() / width;

  if let Some(bias) = bias {
    assert_eq!(bias.len(), out, "bias length against the output width");
  }

  // Sequential on purpose: a reference is read, not raced.
  let mut y = Vec::with_capacity(rows * out);

  for row in x.chunks_exact(width) {
    for (o, w) in weight.chunks_exact(width).enumerate() {
      y.push(dot(row, w) + bias.map_or(0.0, |b| b[o]));
    }
  }

  count.mac(rows * width * out);

  y
}
