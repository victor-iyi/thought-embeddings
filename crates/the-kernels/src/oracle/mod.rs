//! The f64 reference operations, each with a counter of the work it does.
//!
//! Every operation the models use, written in plain Rust over `f64` slices with explicit shapes, so it is obviously
//! right and depends on no tensor library. Arrays are row-major; each function names its layout. The model tests
//! hold a module to these functions, and the closed-form costs to their [`Counter`]s.
//!
//! The loops are sequential: a reference must be easy to read and give one answer, not be fast. A shape that does not
//! match its layout is a caller's bug, so the functions assert their shapes and panic with the mismatch; none of them
//! can fail otherwise.

mod attention;
mod conv;
mod counter;
mod fit;
mod gelu;
mod harmonics;
mod linear;
mod loss;
mod norm;
mod pool;
mod rotary;

pub use attention::attention;
pub use conv::conv1d;
pub use counter::Counter;
pub use fit::{fit_euclidean, fit_zscore};
pub use gelu::{erf, erfc, gelu, normal_cdf};
pub use harmonics::{harmonic_index, real_harmonics};
pub use linear::linear;
pub use loss::{CLIP_EPSILON, VARIANCE_EPSILON, clip_scale, info_nce, info_nce_unique, vicreg};
pub use norm::layer_norm;
pub use pool::attentive_pool;
pub use rotary::{ROTARY_BASE, rotary};

/// A count as an `f64`, exact for every count below 2^53.
#[expect(
  clippy::cast_precision_loss,
  reason = "counts of elements stay far below 2^53, where f64 is exact"
)]
pub(crate) const fn real(count: usize) -> f64 {
  count as f64
}

/// The dot product of two slices of one length.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
  a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A softmax over the entries whose `valid` flag is set; the others get weight zero.
///
/// When no entry is valid every weight is zero, never NaN. The maximum is subtracted before `exp`, so large logits do
/// not overflow.
pub(crate) fn masked_softmax(logits: &[f64], valid: &[bool]) -> Vec<f64> {
  let peak = logits
    .iter()
    .zip(valid)
    .filter(|(_, keep)| **keep)
    .map(|(logit, _)| *logit)
    .fold(f64::NEG_INFINITY, f64::max);

  if peak == f64::NEG_INFINITY {
    return vec![0.0; logits.len()];
  }

  let weights: Vec<f64> = logits
    .iter()
    .zip(valid)
    .map(|(logit, keep)| if *keep { (logit - peak).exp() } else { 0.0 })
    .collect();
  let total: f64 = weights.iter().sum();

  weights.into_iter().map(|weight| weight / total).collect()
}

/// `ln sum exp` over the values an iterator yields; negative infinity when it yields none.
pub(crate) fn log_sum_exp(values: impl Iterator<Item = f64> + Clone) -> f64 {
  let peak = values.clone().fold(f64::NEG_INFINITY, f64::max);

  if peak == f64::NEG_INFINITY {
    return f64::NEG_INFINITY;
  }

  peak + values.map(|value| (value - peak).exp()).sum::<f64>().ln()
}
