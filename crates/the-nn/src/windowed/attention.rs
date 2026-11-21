//! Multi-head self-attention with its own `q`, `k`, `v` and `out` maps and dropout on the attention weights, for the
//! windowed model's three uses: over the electrodes, over the samples of a window and over the words of a reading.

use burn::module::Module;
use burn::nn::Linear;
use burn::tensor::activation::softmax;
use burn::tensor::{Device, Tensor};

use crate::blocks::{BlocksError, Rotation, merge_heads, scores, split_heads};
use crate::dropout::{DropCx, HashDropout};
use crate::error::NnError;
use crate::precision::{lin, linear_layer};

/// `o(dropout(softmax(q k^T / sqrt(head) + mask)) v)` over the heads, with an optional rotary turn of queries and keys.
///
/// Queries, keys and values come from three maps `q`, `k` and `v`, and the heads are merged by `out`. Dropout acts
/// on the attention weights. A masked key adds [`MASKED`] to its score, which absorbs any score of a practical size,
/// so a row whose keys are all masked has equal scores and weighs every key equally.
///
/// [`MASKED`]: crate::blocks::MASKED
#[derive(Module, Debug)]
pub struct Attention {
  /// The query map.
  pub(crate) q: Linear,
  /// The key map.
  pub(crate) k: Linear,
  /// The value map.
  pub(crate) v: Linear,
  /// The output map.
  pub(crate) out: Linear,
  /// Dropout on the attention weights.
  pub(crate) drop: HashDropout,
  /// Attention heads.
  pub(crate) heads: usize,
  /// The width of one head.
  pub(crate) head: usize,
}

impl Attention {
  /// Attention over a width of `width` with `heads` heads, dropping its weights at `rate` at `site`; its parameters
  /// start at zero until [`init::fill`](crate::init::fill).
  ///
  /// # Errors
  ///
  /// [`BlocksError::Heads`] when `heads` is zero or does not divide `width`, and
  /// [`DropoutError::Rate`](crate::dropout::DropoutError::Rate) for a rate outside `[0, 1)`.
  pub fn new(width: usize, heads: usize, rate: f64, site: u32, device: &Device) -> Result<Self, NnError> {
    if width == 0 || heads == 0 || !width.is_multiple_of(heads) {
      return Err(BlocksError::Heads { width, heads }.into());
    }

    Ok(Self {
      q: linear_layer(width, width, device),
      k: linear_layer(width, width, device),
      v: linear_layer(width, width, device),
      out: linear_layer(width, width, device),
      drop: HashDropout::new(site, rate)?,
      heads,
      head: width / heads,
    })
  }

  /// The width of one head.
  #[must_use]
  pub const fn head_width(&self) -> usize {
    self.head
  }

  /// `[N, n, d]`: attention over the `n` rows of each item of `x` `[N, n, d]`, turned by `rotation` when given and
  /// masked by the additive key mask `[N, 1, 1, n]` when given; the items are the rows of `cx`.
  #[must_use]
  pub fn forward(
    &self,
    x: Tensor<3>,
    rotation: Option<&Rotation>,
    mask: Option<&Tensor<4>>,
    cx: &DropCx<'_>,
  ) -> Tensor<3> {
    let turn = |x: Tensor<4>| match rotation {
      Some(rotation) => rotation.apply(x),
      None => x,
    };
    let q = turn(split_heads(lin(&self.q, x.clone()), self.heads));
    let k = turn(split_heads(lin(&self.k, x.clone()), self.heads));
    let v = split_heads(lin(&self.v, x), self.heads);

    // The weights themselves are dropped, and a row whose keys are all masked keeps its uniform weights.
    let weights = self.drop.forward(softmax(scores(q, k, mask), 3), cx);

    lin(&self.out, merge_heads(weights, v))
  }
}
