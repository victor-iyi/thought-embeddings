//! The pre-norm rotary attention block.

use burn::module::Module;
use burn::nn::{LayerNorm, Linear};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Tensor};

use super::{BlocksError, Rotation, merge_heads, scores, split_heads, valid_keys};
use crate::dropout::{DropCx, HashDropout};
use crate::encoder::Constants;
use crate::error::NnError;
use crate::precision::{float_dtype, lin, linear_layer, ln, norm_layer, reduce_dtype};

/// A pre-norm transformer block with rotary attention:
///
/// ```text
/// x = x + drop_a(o(attention(rotate(q(ln1 x)), rotate(k(ln1 x)), v(ln1 x), mask)))
/// x = x + drop_f(fc2(gelu(fc1(ln2 x))))
/// ```
///
/// Scores are `q . k / sqrt(head)` over the heads in one batched product; the softmax runs in f32 or wider, and a
/// query row with no valid key yields zeros.
#[derive(Module, Debug)]
pub struct RotaryBlock {
  /// The norm before attention.
  pub(crate) norm1: LayerNorm,
  /// The query map.
  pub(crate) q: Linear,
  /// The key map.
  pub(crate) k: Linear,
  /// The value map.
  pub(crate) v: Linear,
  /// The output map of attention.
  pub(crate) o: Linear,
  /// The norm before the feed-forward maps.
  pub(crate) norm2: LayerNorm,
  /// The feed-forward map out to the hidden width.
  pub(crate) fc1: Linear,
  /// The feed-forward map back to the model width.
  pub(crate) fc2: Linear,
  /// Dropout after attention.
  pub(crate) attention_drop: HashDropout,
  /// Dropout after the feed-forward maps.
  pub(crate) feed_forward_drop: HashDropout,
  /// Attention heads.
  pub(crate) heads: usize,
  /// The width of one head.
  pub(crate) head: usize,
}

impl RotaryBlock {
  /// A block of `width` with `heads` heads and a feed-forward width `hidden`, dropping at rate `rate` at sites
  /// `site` (after attention) and `site + 1` (after the feed-forward maps).
  ///
  /// Every parameter starts at Burn's zeros or ones; [`init::fill`](crate::init::fill) gives it its initial value.
  ///
  /// # Errors
  ///
  /// [`BlocksError::Heads`] when `heads` is zero or does not divide `width`, and
  /// [`DropoutError::Rate`](crate::dropout::DropoutError::Rate) for a rate outside `[0, 1)`.
  pub fn new(
    width: usize,
    heads: usize,
    hidden: usize,
    rate: f64,
    site: u32,
    device: &Device,
  ) -> Result<Self, NnError> {
    if width == 0 || heads == 0 || !width.is_multiple_of(heads) {
      return Err(BlocksError::Heads { width, heads }.into());
    }

    Ok(Self {
      norm1: norm_layer(width, device),
      q: linear_layer(width, width, device),
      k: linear_layer(width, width, device),
      v: linear_layer(width, width, device),
      o: linear_layer(width, width, device),
      norm2: norm_layer(width, device),
      fc1: linear_layer(width, hidden, device),
      fc2: linear_layer(hidden, width, device),
      attention_drop: HashDropout::new(site, rate)?,
      feed_forward_drop: HashDropout::new(site + 1, rate)?,
      heads,
      head: width / heads,
    })
  }

  /// The width of one head.
  #[must_use]
  pub const fn head_width(&self) -> usize {
    self.head
  }

  /// The block applied to `x` `[W, n, d]` at `positions` `[W, n]`, with the additive key mask `[W, 1, 1, n]`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, positions: &Tensor<2>, mask: &Tensor<4>, cx: &DropCx<'_>) -> Tensor<3> {
    let rotation = Rotation::new(positions, self.head_width(), float_dtype(&x));

    self.forward_rotated(x, &rotation, mask, cx)
  }

  /// The block with the rotation computed already, as a stack shares it between its blocks.
  #[must_use]
  pub fn forward_rotated(&self, x: Tensor<3>, rotation: &Rotation, mask: &Tensor<4>, cx: &DropCx<'_>) -> Tensor<3> {
    self.forward_rotated_held(x, rotation, mask, cx, &Constants::unheld())
  }

  /// [`forward_rotated`](Self::forward_rotated) with the dropout element steps held by `constants`.
  pub(crate) fn forward_rotated_held(
    &self,
    x: Tensor<3>,
    rotation: &Rotation,
    mask: &Tensor<4>,
    cx: &DropCx<'_>,
    constants: &Constants,
  ) -> Tensor<3> {
    let x = self.attention_half_held(x, rotation, mask, cx, constants);

    self.feed_forward_half_held(x, cx, constants)
  }

  /// The attention half of the block, `x + drop_a(o(attention(ln1 x)))`, with the rotation computed already.
  #[must_use]
  pub fn attention_half(&self, x: Tensor<3>, rotation: &Rotation, mask: &Tensor<4>, cx: &DropCx<'_>) -> Tensor<3> {
    self.attention_half_held(x, rotation, mask, cx, &Constants::unheld())
  }

  /// [`attention_half`](Self::attention_half) with the dropout element steps held by `constants`.
  pub(crate) fn attention_half_held(
    &self,
    x: Tensor<3>,
    rotation: &Rotation,
    mask: &Tensor<4>,
    cx: &DropCx<'_>,
    constants: &Constants,
  ) -> Tensor<3> {
    let attended = self.attention(ln(&self.norm1, x.clone()), rotation, mask);

    x + self.attention_drop.forward_held(lin(&self.o, attended), cx, constants)
  }

  /// The feed-forward half of the block, `x + drop_f(fc2(gelu(fc1(ln2 x))))`.
  #[must_use]
  pub fn feed_forward_half(&self, x: Tensor<3>, cx: &DropCx<'_>) -> Tensor<3> {
    self.feed_forward_half_held(x, cx, &Constants::unheld())
  }

  /// [`feed_forward_half`](Self::feed_forward_half) with the dropout element steps held by `constants`.
  pub(crate) fn feed_forward_half_held(&self, x: Tensor<3>, cx: &DropCx<'_>, constants: &Constants) -> Tensor<3> {
    let hidden = gelu(lin(&self.fc1, ln(&self.norm2, x.clone())));

    x + self
      .feed_forward_drop
      .forward_held(lin(&self.fc2, hidden), cx, constants)
  }

  /// Multi-head attention of the normed input `h` `[W, n, d]`, before the output map.
  fn attention(&self, h: Tensor<3>, rotation: &Rotation, mask: &Tensor<4>) -> Tensor<3> {
    let wide = reduce_dtype(float_dtype(&h));
    let q = rotation.apply(split_heads(lin(&self.q, h.clone()), self.heads));
    let k = rotation.apply(split_heads(lin(&self.k, h.clone()), self.heads));
    let v = split_heads(lin(&self.v, h), self.heads);

    // A query row with no valid key gets zeros, not the uniform weights the softmax leaves it.
    let weights = softmax(scores(q, k, Some(mask)), 3) * valid_keys(mask).cast(wide);

    merge_heads(weights, v)
  }
}
