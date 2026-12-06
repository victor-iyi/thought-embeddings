//! The unpadded, strided convolution over time.

use super::Counter;

/// An unpadded convolution over time of `w` windows, each `t` samples of `c` channels.
///
/// `x` is `[w, t, c]`, `kernel` is `[out, c, k]` (PyTorch's and Burn's `Conv1d` layout) and `bias` is `[out]`, so
/// `out = bias.len()` and `k = kernel.len() / (out c)`. Token `i` of window `v` reads the samples from `i * stride`
/// up to `i * stride + k` with no flip (a cross-correlation, as every deep-learning convolution):
///
/// ```text
/// y[v, i, o] = bias[o] + sum_ch sum_j kernel[o, ch, j] x[v, i * stride + j, ch]
/// ```
///
/// No padding is added on either side: the caller has already placed any padding in `x`. A window gives
/// `n = (t - k) / stride + 1` tokens (rounded down), or none when `t < k`, so `t = 4 n + 21` gives exactly `n` tokens
/// at `k = 25`, stride 4. The result is `[w, n, out]`. It counts `w * n * out * c * k` multiply-adds.
///
/// # Panics
///
/// If `stride` is zero or a slice does not match the shapes.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::{Counter, conv1d};
///
/// let mut count = Counter::default();
/// // Five samples of one channel, kernel [1, 2, 3], stride 2: tokens over samples 0..3 and 2..5.
/// let y = conv1d(&[1.0, 2.0, 3.0, 4.0, 5.0], [1, 5, 1], &[1.0, 2.0, 3.0], &[0.5], 2, &mut count);
///
/// assert_eq!(y, [14.5, 26.5]);
/// assert_eq!(count.macs, 6);
/// ```
#[must_use]
#[expect(
  clippy::many_single_char_names,
  reason = "the shape's own names: windows, samples, channels, taps, tokens"
)]
pub fn conv1d(
  x: &[f64],
  [w, t, c]: [usize; 3],
  kernel: &[f64],
  bias: &[f64],
  stride: usize,
  count: &mut Counter,
) -> Vec<f64> {
  assert!(stride > 0, "a stride of zero");
  assert_eq!(x.len(), w * t * c, "x against [w, t, c] = [{w}, {t}, {c}]");

  let out = bias.len();

  assert!(
    out * c > 0 && kernel.len().is_multiple_of(out * c),
    "kernel holds {} values for [{out}, {c}, k]",
    kernel.len()
  );

  let k = kernel.len() / (out * c);

  assert!(k > 0, "an empty kernel");

  let n = if t >= k { (t - k) / stride + 1 } else { 0 };

  if w == 0 || n == 0 {
    return Vec::new();
  }

  let mut y = Vec::with_capacity(w * n * out);

  // Sequential on purpose: a reference is read, not raced.
  for window in x.chunks_exact(t * c) {
    for token in 0..n {
      let start = token * stride;

      for (o, filter) in kernel.chunks_exact(c * k).enumerate() {
        let mut sum = bias[o];

        for (ch, taps) in filter.chunks_exact(k).enumerate() {
          for (j, tap) in taps.iter().enumerate() {
            sum += tap * window[(start + j) * c + ch];
          }
        }

        y.push(sum);
      }
    }
  }

  count.mac(w * n * out * c * k);

  y
}
