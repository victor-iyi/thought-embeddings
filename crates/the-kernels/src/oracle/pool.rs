//! The attentive pool: a masked softmax over a learned score, then a weighted sum.

use super::{Counter, dot, masked_softmax};

/// Pools `n` rows of width `d` into one: a softmax over the learned scores of the valid rows weights their sum.
///
/// `x` is `[n, d]`, `score` is `[d]` and `bias` a scalar, so row `i` scores `x_i . score + bias` (the bias shifts every
/// score alike, so it cancels in the softmax; it is kept because the model learns it). Rows with `valid[i]` false get
/// weight zero; when none is valid the result is zero, never NaN. The result is `[d]`:
///
/// ```text
/// y = sum_i softmax_i(x_i . score + bias over valid i) x_i
/// ```
///
/// It counts `n d` multiply-adds for the scores and `n + n d` element operations: the softmax and the weighting.
/// The weighted sum's `n d` products are element operations, not multiply-adds, because the closed form of a pool
/// counts `n d` multiply-adds in all.
///
/// # Panics
///
/// If `x` does not hold `n d` values for `n = valid.len()` and `d = score.len()`.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::{Counter, attentive_pool};
///
/// let mut count = Counter::default();
/// // Scores ln 2 and 0: weights 2/3 and 1/3 over the rows [1, 0] and [0, 1].
/// let y = attentive_pool(&[1.0, 0.0, 0.0, 1.0], [2, 2], &[2.0_f64.ln(), 0.0], 0.0, &[true, true], &mut count);
///
/// assert!((y[0] - 2.0 / 3.0).abs() < 1e-15 && (y[1] - 1.0 / 3.0).abs() < 1e-15);
/// assert_eq!(count.macs, 4);
/// ```
#[must_use]
pub fn attentive_pool(
  x: &[f64],
  [n, d]: [usize; 2],
  score: &[f64],
  bias: f64,
  valid: &[bool],
  count: &mut Counter,
) -> Vec<f64> {
  assert_eq!(valid.len(), n, "valid against n");
  assert_eq!(score.len(), d, "score against d");
  assert_eq!(x.len(), n * d, "x against [n, d] = [{n}, {d}]");

  let mut y = vec![0.0; d];

  count.mac(n * d);
  count.element(n + n * d);

  if d == 0 {
    return y;
  }

  // Sequential on purpose: a reference is read, not raced.
  let logits: Vec<f64> = x.chunks_exact(d).map(|row| dot(row, score) + bias).collect();
  let weights = masked_softmax(&logits, valid);

  for (row, weight) in x.chunks_exact(d).zip(&weights) {
    for (out, value) in y.iter_mut().zip(row) {
      *out += weight * value;
    }
  }

  y
}
