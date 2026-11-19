//! The contrastive loss in its two forms, the variance and covariance terms, and the global clip factor.

use super::{dot, log_sum_exp, real};

/// The floor inside the square root of the variance term: `sqrt(Var + 1e-4)`.
pub const VARIANCE_EPSILON: f64 = 1e-4;

/// The floor added to the gradient norm before the clip divides by it: `min(1, clip / (norm + 1e-6))`.
pub const CLIP_EPSILON: f64 = 1e-6;

/// The symmetric multi-positive InfoNCE loss over the `[B, B]` logits: `(L_e2t + L_t2e) / 2`.
///
/// `z` is `[B, dim]` (sentence vectors) and `t` is `[B, dim]` (the text of each reading, repeated when readings share
/// a text); both are used as given, so pass unit vectors. `scale` multiplies every logit, `l[i, j] = scale z_i . t_j`.
/// `positive` and `candidate` are `[B, B]`, row `i` naming anchor `i`'s positives `P(i)` and candidates `K(i)`; a
/// positive always counts as a candidate, so the denominator runs over `P(i)` united with `K(i)`.
///
/// ```text
/// L_e2t = mean over anchors i with a positive of  -ln [ sum_{j in P(i)} exp l[i, j] / sum_{k in P(i) or K(i)} exp l[i, k] ]
/// L_t2e = the same over the transpose: anchor i is text t_i, its positives are the j with positive[j, i], its
///         candidates the k with candidate[k, i], and the logits are l[j, i]
/// ```
///
/// The transpose is the Python system's (`logits.T` with `cand.T`); for the symmetric masks a batch builds, it is
/// "the same with the roles of z and t exchanged". An anchor with no positive (a padding row) is left out; with no
/// anchors at all a direction is zero. Log-sum-exp subtracts its maximum first, so no logit overflows.
///
/// # Panics
///
/// If `z` and `t` are not `[B, dim]` or a mask is not `[B, B]`.
///
/// # Examples
///
/// ```
/// // Two orthogonal readings, each its own positive, at scale ln 3: every anchor gives -ln(3 / (3 + 1)) = ln(4/3).
/// let eye = [1.0, 0.0, 0.0, 1.0];
/// let loss = the_kernels::oracle::info_nce(&eye, &eye, 2, 3.0_f64.ln(), &[true, false, false, true], &[true; 4]);
///
/// assert!((loss - (4.0_f64 / 3.0).ln()).abs() < 1e-15);
/// ```
#[must_use]
pub fn info_nce(z: &[f64], t: &[f64], dim: usize, scale: f64, positive: &[bool], candidate: &[bool]) -> f64 {
  let b = rows(z, dim);

  assert_eq!(t.len(), z.len(), "t against z");
  assert_eq!(positive.len(), b * b, "positive against [B, B]");
  assert_eq!(candidate.len(), b * b, "candidate against [B, B]");

  let logit = |i: usize, j: usize| scale * dot(&z[i * dim..(i + 1) * dim], &t[j * dim..(j + 1) * dim]);
  let pos = |i: usize, j: usize| positive[i * b + j];
  let cand = |i: usize, j: usize| positive[i * b + j] || candidate[i * b + j];

  // Sequential on purpose: a reference is read, not raced.
  let e2t = mean_over((0..b).filter(|&i| (0..b).any(|j| pos(i, j))).map(|i| {
    let numerator = log_sum_exp((0..b).filter(|&j| pos(i, j)).map(|j| logit(i, j)));
    let denominator = log_sum_exp((0..b).filter(|&k| cand(i, k)).map(|k| logit(i, k)));

    denominator - numerator
  }));

  let t2e = mean_over((0..b).filter(|&i| (0..b).any(|j| pos(j, i))).map(|i| {
    let numerator = log_sum_exp((0..b).filter(|&j| pos(j, i)).map(|j| logit(j, i)));
    let denominator = log_sum_exp((0..b).filter(|&k| cand(k, i)).map(|k| logit(k, i)));

    denominator - numerator
  }));

  f64::midpoint(e2t, t2e)
}

/// The same loss computed against the `U` unique texts, with `ln count` added to each column.
///
/// `z` is `[B, dim]`, `t` is `[U, dim]` (each text once) and `column[i]` is the text of reading `i`. `candidate` and
/// `count` are `[B, U]`: whether text `u` is a candidate of anchor `i`, and `c[i, u]`, how many of the batch's
/// readings of text `u` are in anchor `i`'s candidates. With `l[i, u] = scale z_i . t_u`:
///
/// ```text
/// L_e2t over anchors i with c[i, column[i]] > 0:
///   -ln [ exp(l[i, column[i]] + ln c[i, column[i]]) / sum_{u candidate or u = column[i], c[i, u] > 0} exp(l[i, u] + ln c[i, u]) ]
/// L_t2e over the same anchors i, text u = column[i]:
///   -ln [ sum_{real j, column[j] = u} exp l[j, u] / sum_{real k, column[k] = u or candidate[k, u]} exp l[k, u] ]
/// ```
///
/// A reading is real when `c[i, column[i]] > 0`. Duplicated columns of the `[B, B]` form are equal, so the e2t sum is
/// the same at `1 / P` of the logits, and the t2e term reads the same `[B, U]` logits by column. The two forms agree
/// when every reading of a candidate text is a candidate (candidacy depends on the text alone) and `count` holds
/// those readings; a band that admits some readings of a text and not others has no `[B, U]` t2e, since the
/// transpose needs a mask per reading.
///
/// # Panics
///
/// If `z` is not `[B, dim]`, `t` not `[U, dim]` with `U = candidate.len() / B`, `column` not `[B]`, `count` not `[B,
/// U]`, or a `column` entry not below `U`.
#[must_use]
#[expect(clippy::many_single_char_names, reason = "the names of the loss formula: z, t, B, U")]
pub fn info_nce_unique(
  z: &[f64],
  t: &[f64],
  dim: usize,
  scale: f64,
  column: &[u32],
  candidate: &[bool],
  count: &[u16],
) -> f64 {
  let b = rows(z, dim);
  let u = candidate.len().checked_div(b).unwrap_or(0);

  assert_eq!(column.len(), b, "column against B");
  assert_eq!(candidate.len(), b * u, "candidate against [B, U]");
  assert_eq!(count.len(), b * u, "count against [B, U]");
  assert_eq!(t.len(), u * dim, "t against [U, dim]");

  let text: Vec<usize> = column.iter().map(|c| *c as usize).collect();

  assert!(text.iter().all(|c| *c < u), "a column at or past U = {u}");

  let logit = |i: usize, v: usize| scale * dot(&z[i * dim..(i + 1) * dim], &t[v * dim..(v + 1) * dim]);
  let counted = |i: usize, v: usize| f64::from(count[i * u + v]).ln();
  let real_row = |i: usize| count[i * u + text[i]] > 0;
  let cand = |i: usize, v: usize| (candidate[i * u + v] || v == text[i]) && count[i * u + v] > 0;

  // Sequential on purpose: a reference is read, not raced.
  let e2t = mean_over((0..b).filter(|&i| real_row(i)).map(|i| {
    let numerator = logit(i, text[i]) + counted(i, text[i]);
    let denominator = log_sum_exp((0..u).filter(|&v| cand(i, v)).map(|v| logit(i, v) + counted(i, v)));

    denominator - numerator
  }));

  let t2e = mean_over((0..b).filter(|&i| real_row(i)).map(|i| {
    let v = text[i];
    let readers = (0..b).filter(|&j| real_row(j) && text[j] == v);
    let numerator = log_sum_exp(readers.map(|j| logit(j, v)));
    let rivals = (0..b).filter(|&k| real_row(k) && (text[k] == v || candidate[k * u + v]));
    let denominator = log_sum_exp(rivals.map(|k| logit(k, v)));

    denominator - numerator
  }));

  f64::midpoint(e2t, t2e)
}

/// The variance and covariance terms on the head's output `u` (`[N, dim]`, real rows only, before normalisation).
///
/// ```text
/// L_var = mean_d max(0, 1 - sqrt(Var_d + 1e-4))      Var_d biased: divided by N
/// L_cov = (1 / dim) sum_{a != b} Cov_ab^2              Cov unbiased: divided by N - 1
/// ```
///
/// The divisors are the Python system's (`var(unbiased=False)`, then `/ (n - 1)`). Fewer than two rows give `(0, 0)`,
/// as there.
///
/// # Panics
///
/// If `u` is not a whole number of rows of `dim`.
///
/// # Examples
///
/// ```
/// // Rows [0, 0] and [1, 1]: each variance 1/4, so L_var = 1 - sqrt(0.2501); Cov_01 = 1/2, so L_cov = 2 (1/4) / 2.
/// let (var, cov) = the_kernels::oracle::vicreg(&[0.0, 0.0, 1.0, 1.0], 2);
///
/// assert!((var - (1.0 - 0.2501_f64.sqrt())).abs() < 1e-15);
/// assert!((cov - 0.25).abs() < 1e-15);
/// ```
#[must_use]
pub fn vicreg(u: &[f64], dim: usize) -> (f64, f64) {
  let n = rows(u, dim);

  if n < 2 || dim == 0 {
    return (0.0, 0.0);
  }

  let mean: Vec<f64> = (0..dim)
    .map(|d| u.chunks_exact(dim).map(|row| row[d]).sum::<f64>() / real(n))
    .collect();
  let centred: Vec<f64> = u
    .chunks_exact(dim)
    .flat_map(|row| row.iter().zip(&mean).map(|(v, m)| v - m))
    .collect();
  let moment = |a: usize, b: usize| centred.chunks_exact(dim).map(|row| row[a] * row[b]).sum::<f64>();

  // Sequential on purpose: a reference is read, not raced.
  let var = (0..dim)
    .map(|d| (1.0 - (moment(d, d) / real(n) + VARIANCE_EPSILON).sqrt()).max(0.0))
    .sum::<f64>()
    / real(dim);
  let mut cov = 0.0;

  for a in 0..dim {
    for b in (0..dim).filter(|b| *b != a) {
      let c = moment(a, b) / real(n - 1);

      cov += c * c;
    }
  }

  (var, cov / real(dim))
}

/// The factor a global-norm clip multiplies every gradient by: `min(1, clip / (norm + 1e-6))`.
///
/// `norm` is the L2 norm of all gradients together, `sqrt(sum over every tensor and element of g^2)`, not one per
/// tensor; this is PyTorch's `clip_grad_norm_`.
///
/// # Examples
///
/// ```
/// use the_kernels::oracle::clip_scale;
///
/// // Norm 5 over two tensors: a clip of 1 scales by 1 / (5 + 1e-6); a clip of 10 leaves them.
/// assert_eq!(clip_scale(&[&[3.0], &[4.0]], 1.0), 1.0 / (5.0 + 1e-6));
/// assert_eq!(clip_scale(&[&[3.0], &[4.0]], 10.0), 1.0);
/// ```
#[must_use]
pub fn clip_scale(grads: &[&[f64]], clip: f64) -> f64 {
  let norm = grads.iter().flat_map(|g| g.iter()).map(|g| g * g).sum::<f64>().sqrt();

  (clip / (norm + CLIP_EPSILON)).min(1.0)
}

/// The number of `dim`-wide rows in `x`.
fn rows(x: &[f64], dim: usize) -> usize {
  if dim == 0 {
    assert!(x.is_empty(), "values with a width of zero");

    return 0;
  }

  assert!(
    x.len().is_multiple_of(dim),
    "{} values, not whole rows of {dim}",
    x.len()
  );

  x.len() / dim
}

/// The mean of the values; zero when there are none.
fn mean_over(values: impl Iterator<Item = f64>) -> f64 {
  let (sum, n) = values.fold((0.0, 0_usize), |(sum, n), value| (sum + value, n + 1));

  if n == 0 { 0.0 } else { sum / real(n) }
}
