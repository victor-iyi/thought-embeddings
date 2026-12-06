//! The shared blocks: the pre-norm rotary attention block, a stack of them, and the attentive pool.
//!
//! Attention is written from primitives: batched matrix products over heads, a rotary turn of queries and keys by
//! each token's position, and an additive key mask `[W, 1, 1, n]` that broadcasts and is never expanded. Every
//! reduction (softmax, norm statistics, pooling) runs in f32 or wider, and a row with no valid key yields zeros.

mod block;
mod pool;
mod rotary;
mod stack;

use burn::tensor::{Bool, Tensor};

use crate::precision::{float_dtype, matmul, reduce_dtype};

pub use block::RotaryBlock;
pub use pool::AttentivePool;
pub use rotary::Rotation;
pub(crate) use rotary::{frequencies, frequency_table};
pub use stack::RotaryStack;

/// The errors of the `blocks` module.
///
/// # Examples
///
/// ```
/// use the_nn::blocks::BlocksError;
///
/// let error = BlocksError::Heads { width: 10, heads: 3 };
///
/// assert!(error.to_string().starts_with("a block of width 10 cannot have 3 heads"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum BlocksError {
  /// A width that the heads do not divide, or a size of zero.
  #[error("a block of width {width} cannot have {heads} heads: the heads must divide the width, and neither may be 0")]
  Heads {
    /// The model width.
    width: usize,
    /// The heads asked for.
    heads: usize,
  },
}

// Far below any score, yet finite: a masked key's weight underflows to exactly zero, and a row whose keys are all
// masked has no infinity to turn into NaN (its weights are then zeroed by the key mask).
/// The additive mask value of a key that may not be attended to.
pub const MASKED: f32 = -1e30;

/// The additive key mask `[W, 1, 1, n]` of a validity table `[W, n]`: 0 where a key is valid, [`MASKED`] where not.
///
/// # Examples
///
/// ```
/// use burn::tensor::{Bool, Device, Tensor, TensorData};
///
/// let device = Device::flex();
/// let valid = Tensor::<2, Bool>::from_data(TensorData::new(vec![true, false], [1, 2]), &device);
///
/// let mask: Vec<f32> = the_nn::blocks::key_mask(valid).into_data().try_to_vec().expect("f32 data");
/// assert_eq!(mask, [0.0, the_nn::blocks::MASKED]);
/// ```
#[must_use]
pub fn key_mask(valid: Tensor<2, Bool>) -> Tensor<4> {
  let [windows, keys] = valid.dims();

  valid
    .bool_not()
    .float()
    .mul_scalar(MASKED)
    .reshape([windows, 1, 1, keys])
}

/// Where the keys of an additive mask are valid, as 1.0 and 0.0 in the mask's own shape.
fn valid_keys<const D: usize>(mask: &Tensor<D>) -> Tensor<D> {
  mask.clone().greater_elem(MASKED / 2.0).float()
}

/// `[N, heads, n, head]`: the rows of `x` `[N, n, heads * head]` split into `heads` heads.
pub(crate) fn split_heads(x: Tensor<3>, heads: usize) -> Tensor<4> {
  let [items, rows, width] = x.dims();

  x.reshape([items, rows, heads, width / heads]).swap_dims(1, 2)
}

/// `[N, heads, n, n]`, in f32 or wider: the scores `q k^T / sqrt(head)` of `q` and `k` `[N, heads, n, head]`, plus
/// the additive key mask `[N, 1, 1, n]` when one is given.
pub(crate) fn scores(q: Tensor<4>, k: Tensor<4>, mask: Option<&Tensor<4>>) -> Tensor<4> {
  let [.., head] = q.dims();
  let wide = reduce_dtype(float_dtype(&q));

  #[expect(
    clippy::cast_precision_loss,
    reason = "a head's width is a small integer, exact in f64"
  )]
  let scale = 1.0 / (head as f64).sqrt();

  let scores = matmul(q, k.swap_dims(2, 3)).cast(wide).mul_scalar(scale);

  match mask {
    Some(mask) => scores + mask.clone().cast(wide),
    None => scores,
  }
}

/// `[N, n, heads * head]`: the attention `weights` `[N, heads, n, n]` applied to `v` `[N, heads, n, head]` in `v`'s
/// dtype, the heads merged back into one width.
pub(crate) fn merge_heads(weights: Tensor<4>, v: Tensor<4>) -> Tensor<3> {
  let [items, heads, rows, head] = v.dims();
  let dtype = float_dtype(&v);

  matmul(weights.cast(dtype), v)
    .swap_dims(1, 2)
    .reshape([items, rows, heads * head])
}
