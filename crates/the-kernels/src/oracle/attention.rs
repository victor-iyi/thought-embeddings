//! Scaled dot-product attention over heads, with a key mask.

use super::{Counter, dot, masked_softmax, real};

/// Multi-head scaled dot-product attention of one sequence, masking padded keys.
///
/// `q`, `k` and `v` are `[n, heads, dim]` (token-major, already split into heads and, where the block asks, already
/// rotated). For each head and query `i`, the scores are `q_i . k_j / sqrt(dim)` over every key `j`; a key with
/// `valid[j]` false is dropped before the softmax, and the output is the softmax-weighted sum of the values:
///
/// ```text
/// y[i, h] = sum_j softmax_j(q[i, h] . k[j, h] / sqrt(dim) over valid j) v[j, h]
/// ```
///
/// `valid` masks keys only: every query row is computed, a padded one included. When no key is valid, every output
/// is zero, never NaN. The result is `[n, heads, dim]`. It counts the dense work, `2 n^2 heads dim` multiply-adds
/// (the scores and their use) and `heads n^2` element operations (the softmax), whatever the mask.
///
/// # Panics
///
/// If a slice does not hold `n heads dim` values for `n = valid.len()`.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::{Counter, attention};
///
/// let mut count = Counter::default();
/// // Query 0 scores the keys 0 and ln 3, so weights 1/4 and 3/4 over values 4 and 8: 7. Query 1 scores 0 and 0: 6.
/// let q = [3.0_f64.ln(), 0.0];
/// let y = attention(&q, &[0.0, 1.0], &[4.0, 8.0], [2, 1, 1], &[true, true], &mut count);
///
/// assert!((y[0] - 7.0).abs() < 1e-14 && (y[1] - 6.0).abs() < 1e-14);
/// assert_eq!(count.macs, 8);
/// ```
#[must_use]
#[expect(
  clippy::many_single_char_names,
  reason = "the names of the attention formula: q, k, v, n, y"
)]
pub fn attention(
  q: &[f64],
  k: &[f64],
  v: &[f64],
  [n, heads, dim]: [usize; 3],
  valid: &[bool],
  count: &mut Counter,
) -> Vec<f64> {
  assert_eq!(valid.len(), n, "valid against n");

  for (name, tensor) in [("q", q), ("k", k), ("v", v)] {
    assert_eq!(
      tensor.len(),
      n * heads * dim,
      "{name} against [n, heads, dim] = [{n}, {heads}, {dim}]"
    );
  }

  let scale = 1.0 / real(dim).sqrt();
  let at = |token: usize, head: usize| (token * heads + head) * dim..(token * heads + head + 1) * dim;
  let mut y = vec![0.0; n * heads * dim];

  // Sequential on purpose: a reference is read, not raced.
  for head in 0..heads {
    for i in 0..n {
      let scores: Vec<f64> = (0..n).map(|j| dot(&q[at(i, head)], &k[at(j, head)]) * scale).collect();
      let weights = masked_softmax(&scores, valid);
      let out = &mut y[at(i, head)];

      for (j, weight) in weights.iter().enumerate() {
        for (o, value) in out.iter_mut().zip(&v[at(j, head)]) {
          *o += weight * value;
        }
      }
    }
  }

  count.mac(2 * n * n * heads * dim);
  count.element(heads * n * n);

  y
}
