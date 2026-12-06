//! The loss's arithmetic on the device: the two InfoNCE directions or D-SigLIP over the `[B, U]` logits, and the
//! variance and covariance terms. Every reduction to a scalar is [`sum_all`]; softmax and log-sum-exp run in f32.

use burn::tensor::{Bool, Int, Tensor, activation};
use the_compute::ops::sum_all;

use super::masks::StepMasks;

/// The floor inside the variance term's square root: `sqrt(Var + 1e-4)`.
pub const VARIANCE_EPSILON: f64 = 1e-4;

/// The smallest norm a sentence vector is divided by, so a zero row stays zero.
const NORM_FLOOR: f64 = 1e-12;

// The floor is taken on the squared norm, before the root: a padding row is exactly zero, and the root's derivative
// at zero is infinite, so a floor after it would carry `0 * inf`, a NaN, into every gradient of the step.
/// `x` divided by its rows' L2 norms (each at least [`NORM_FLOOR`]).
pub(super) fn unit_rows(x: Tensor<2>) -> Tensor<2> {
  let shape = x.dims();
  let norm = x.clone().square().sum_dim(1).clamp_min(NORM_FLOOR * NORM_FLOOR).sqrt();

  x / norm.expand(shape)
}

/// `ln sum exp` of `x` along `dim` over the entries `keep` marks; a row with none kept gives the most negative f32.
///
/// A masked entry takes `f32::MIN`, never an infinity, so no path through the mask carries a NaN. The maximum is
/// subtracted first (and held constant: its gradient cancels), so no entry overflows.
fn masked_log_sum_exp(x: Tensor<2>, keep: Tensor<2, Bool>, dim: usize) -> Tensor<2> {
  let shape = x.dims();
  let x = x.mask_fill(keep.bool_not(), f32::MIN);
  let peak = x.clone().max_dim(dim).detach();
  let total = (x - peak.clone().expand(shape)).exp().sum_dim(dim);

  peak + total.log()
}

/// The two directions of the masked multi-positive InfoNCE over `logits` (`[B, U]`, scale applied): `(e2t, t2e)`.
///
/// ```text
/// e2t = 1/|V| sum_{i in V}  lse_{u kept}(l[i, u] + ln c[i, u]) - (l[i, own] + ln c[i, own])
/// t2e = 1/|V| sum_u  readers(u) * [ lse_{k rival of u} l[k, u] - lse_{j reads u} l[j, u] ]
/// ```
///
/// Each real anchor's text-to-EEG term is its text's, so a text counts once per reading of it.
pub(super) fn info_nce(logits: Tensor<2>, masks: &StepMasks) -> (Tensor<1>, Tensor<1>) {
  let anchors = f64::from(masks.anchors);

  let shifted = logits.clone() + masks.offset.clone();
  let denominator = masked_log_sum_exp(shifted.clone(), masks.keep.clone(), 1);
  let numerator = masked_log_sum_exp(shifted, masks.own.clone(), 1);
  let per_anchor = (denominator - numerator).mask_fill(masks.real.clone().bool_not(), 0.0);
  let e2t = sum_all(per_anchor).div_scalar(anchors);

  let rivals = masked_log_sum_exp(logits.clone(), masks.rival.clone(), 0);
  let readers = masked_log_sum_exp(logits, masks.own.clone(), 0);
  let t2e = sum_all((rivals - readers) * masks.readers.clone()).div_scalar(anchors);

  (e2t, t2e)
}

/// D-SigLIP over `logits` (`[B, U]`, scale and bias applied): each real anchor's own text a positive and every other
/// kept text a negative.
///
/// ```text
/// L_sig = - 1/|V| sum_{i in V} sum_{u kept} log sigmoid(y_iu l[i, u])      y_iu = +1 for i's own text, else -1
/// ```
///
/// A text read several times in the step is one column, so a reading is never scored against a repeat of its own word.
pub(super) fn d_siglip(logits: Tensor<2>, masks: &StepMasks) -> Tensor<1> {
  let anchors = f64::from(masks.anchors);
  let sign = masks.own.clone().float().mul_scalar(2.0).sub_scalar(1.0);
  let per_pair = activation::log_sigmoid(logits * sign).mask_fill(masks.keep.clone().bool_not(), 0.0);

  sum_all(per_pair).neg().div_scalar(anchors)
}

/// The variance and covariance terms on `u` (`[B, d]`, before normalisation) over the real rows: `(L_var, L_cov)`.
///
/// ```text
/// L_var = mean_d max(0, 1 - sqrt(Var_d + 1e-4))      Var biased: divided by N
/// L_cov = (1 / d) sum_{a != b} Cov_ab^2              Cov unbiased: divided by N - 1
/// ```
///
/// Fewer than two real rows give zeros: there is no spread to measure.
pub(super) fn vicreg(u: Tensor<2>, masks: &StepMasks) -> (Tensor<1>, Tensor<1>) {
  let device = u.device();
  let [rows, dim] = u.dims();
  let n = f64::from(masks.anchors);

  if masks.anchors < 2 || dim == 0 {
    return (Tensor::zeros([1], &device), Tensor::zeros([1], &device));
  }

  let weight = masks.weight.clone().expand([rows, dim]);
  let mean = (u.clone() * weight.clone()).sum_dim(0).div_scalar(n);
  let centred = (u - mean.expand([rows, dim])) * weight;

  let variance = centred.clone().square().sum_dim(0).div_scalar(n);
  let spread = activation::relu(variance.add_scalar(VARIANCE_EPSILON).sqrt().neg().add_scalar(1.0));
  #[expect(clippy::cast_precision_loss, reason = "a vector width is far below 2^52")]
  let width = dim as f64;
  let l_var = sum_all(spread).div_scalar(width);

  // The diagonal is masked out rather than subtracted, so no large variance cancels against the small covariances.
  // Its mask comes from one short range broadcast both ways, with no scatter.
  let covariance = centred.clone().transpose().matmul(centred).div_scalar(n - 1.0);
  #[expect(clippy::cast_possible_wrap, reason = "a vector width is far below 2^63")]
  let index = Tensor::<1, Int>::arange(0..dim as i64, &device);
  let diagonal = index
    .clone()
    .unsqueeze_dim::<2>(1)
    .expand([dim, dim])
    .equal(index.unsqueeze_dim::<2>(0).expand([dim, dim]));
  let l_cov = sum_all(covariance.mask_fill(diagonal, 0.0).square()).div_scalar(width);

  (l_var, l_cov)
}
