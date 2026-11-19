//! The attentive pool: a masked softmax over a learned score, then a weighted sum.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::softmax;
use burn::tensor::{Device, Tensor};

use super::valid_keys;
use crate::precision::{float_dtype, lin, linear_layer, matmul, reduce_dtype};

/// Pools the rows of each item into one: `y = sum_i softmax_i(score(x_i) over valid i) x_i`.
///
/// The score is a `Linear` to one value. Weights and the weighted sum run in f32 or wider; an item with no valid row
/// pools to zeros.
#[derive(Module, Debug)]
pub struct AttentivePool {
  /// The learned score of a row.
  pub(crate) score: Linear,
}

impl AttentivePool {
  /// A pool over rows of `width`; its parameters start at zero until [`init::fill`](crate::init::fill).
  #[must_use]
  pub fn new(width: usize, device: &Device) -> Self {
    Self {
      score: linear_layer(width, 1, device),
    }
  }

  /// `[B, d]`: the rows of `x` `[B, n, d]` pooled under the additive mask `[B, 1, 1, n]`, in `x`'s dtype.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, mask: &Tensor<4>) -> Tensor<2> {
    let [items, rows, width] = x.dims();
    let dtype = float_dtype(&x);
    let wide = reduce_dtype(dtype);
    let mask = mask.clone().reshape([items, 1, rows]);
    let scores = lin(&self.score, x.clone()).reshape([items, 1, rows]).cast(wide) + mask.clone().cast(wide);
    let weights = softmax(scores, 2) * valid_keys(&mask).cast(wide);

    matmul(weights, x.cast(wide)).reshape([items, width]).cast(dtype)
  }
}
