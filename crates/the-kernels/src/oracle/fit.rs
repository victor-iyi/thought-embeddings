//! The fitted affine normalisation of a window: z-score or Euclidean alignment, then the masks.

/// The z-score fit of one window: `x' = ((x - shift) * scale) * good * valid`.
///
/// `x` is `[t, channels]`; `shift`, `scale` and `good` are `[channels]` (one fit group, one recording class);
/// `valid` is `[t]`. The fit **multiplies** by `scale`, never divides by it, and a
/// bad channel or invalid sample is multiplied by zero, in that order, as the device does. The result is `[t,
/// channels]`. Element operations only; nothing is counted.
///
/// # Panics
///
/// If a slice does not match `[t, channels]` with `t = valid.len()`.
///
/// # Examples
///
/// ```
/// // (3 - 1) * 0.5 = 1 on the good channel; the bad channel reads zero.
/// let y = the_kernels::oracle::fit_zscore(&[3.0, 5.0], 2, &[1.0, 2.0], &[0.5, 2.0], &[true, false], &[true]);
///
/// assert_eq!(y, [1.0, 0.0]);
/// ```
#[must_use]
pub fn fit_zscore(x: &[f64], channels: usize, shift: &[f64], scale: &[f64], good: &[bool], valid: &[bool]) -> Vec<f64> {
  check(x, channels, shift, good, valid);
  assert_eq!(scale.len(), channels, "scale against the channels");

  let mut y = Vec::with_capacity(x.len());

  // Sequential on purpose: a reference is read, not raced.
  for (row, keep) in x.chunks_exact(channels.max(1)).zip(valid) {
    for (c, value) in row.iter().enumerate() {
      y.push(((value - shift[c]) * scale[c]) * mask(good[c]) * mask(*keep));
    }
  }

  y
}

/// The Euclidean-alignment fit of one window: `x' = ((x - shift) matmul matrix^T) * good * valid`.
///
/// `x` is `[t, channels]`, `shift` and `good` are `[channels]`, `matrix` is `[channels, channels]` and `valid` is
/// `[t]`. Output channel `c` is row `c` of `matrix` dotted with the shifted sample, `sum_j matrix[c, j] (x[j] -
/// shift[j])`; `good` masks the output channel. The result is `[t, channels]`. Nothing is counted.
///
/// # Panics
///
/// If a slice does not match `[t, channels]` with `t = valid.len()`, or `matrix` is not `channels^2` long.
///
/// # Examples
///
/// ```
/// // x - shift = [2, 3]; rows [1, 1] and [0, 2] of the matrix give 5 and 6.
/// let matrix = [1.0, 1.0, 0.0, 2.0];
/// let y = the_kernels::oracle::fit_euclidean(&[3.0, 5.0], 2, &[1.0, 2.0], &matrix, &[true, true], &[true]);
///
/// assert_eq!(y, [5.0, 6.0]);
/// ```
#[must_use]
pub fn fit_euclidean(
  x: &[f64],
  channels: usize,
  shift: &[f64],
  matrix: &[f64],
  good: &[bool],
  valid: &[bool],
) -> Vec<f64> {
  check(x, channels, shift, good, valid);
  assert_eq!(matrix.len(), channels * channels, "matrix against [channels, channels]");

  let mut y = Vec::with_capacity(x.len());

  // Sequential on purpose: a reference is read, not raced.
  for (row, keep) in x.chunks_exact(channels.max(1)).zip(valid) {
    let centred: Vec<f64> = row.iter().zip(shift).map(|(value, s)| value - s).collect();

    for (c, weights) in matrix.chunks_exact(channels).enumerate() {
      y.push(super::dot(weights, &centred) * mask(good[c]) * mask(*keep));
    }
  }

  y
}

/// Asserts the shapes both fits share.
fn check(x: &[f64], channels: usize, shift: &[f64], good: &[bool], valid: &[bool]) {
  assert_eq!(
    x.len(),
    valid.len() * channels,
    "x against [t, channels] = [{}, {channels}]",
    valid.len()
  );
  assert_eq!(shift.len(), channels, "shift against the channels");
  assert_eq!(good.len(), channels, "good against the channels");
}

/// A flag as the factor the device multiplies by.
const fn mask(keep: bool) -> f64 {
  if keep { 1.0 } else { 0.0 }
}
