//! A stack of rotary blocks with a final norm.

use burn::module::Module;
use burn::nn::LayerNorm;
use burn::tensor::{Device, Tensor};

use super::{RotaryBlock, Rotation};
use crate::config::StackConfig;
use crate::dropout::DropCx;
use crate::encoder::Constants;
use crate::error::NnError;
use crate::precision::{float_dtype, ln, norm_layer};

/// `layers` pre-norm rotary blocks, then a `LayerNorm`; the rotation is computed once and shared.
#[derive(Module, Debug)]
pub struct RotaryStack {
  /// The blocks, in order.
  pub(crate) blocks: Vec<RotaryBlock>,
  /// The final norm.
  pub(crate) norm: LayerNorm,
}

impl RotaryStack {
  /// The stack `config` describes, its feed-forward width four times its width, dropping at `rate`.
  ///
  /// Block `i` drops at sites `first_site + 2 i` and `first_site + 2 i + 1`, so a stack uses [`sites`](Self::sites)
  /// site numbers from `first_site` on.
  ///
  /// # Errors
  ///
  /// The errors of [`StackConfig::validate`] and [`RotaryBlock::new`].
  pub fn new(config: &StackConfig, rate: f64, first_site: u32, device: &Device) -> Result<Self, NnError> {
    config.validate("stack")?;

    let width = config.width as usize;
    let blocks = (0..config.layers)
      .map(|layer| {
        RotaryBlock::new(
          width,
          config.heads as usize,
          config.feed_forward(),
          rate,
          first_site + 2 * layer,
          device,
        )
      })
      .collect::<Result<Vec<_>, _>>()?;

    Ok(Self {
      blocks,
      norm: norm_layer(width, device),
    })
  }

  /// The dropout sites a stack of `config` uses: two per block.
  #[must_use]
  pub const fn sites(config: &StackConfig) -> u32 {
    2 * config.layers
  }

  /// The blocks, in order, before the final norm.
  #[must_use]
  pub fn blocks(&self) -> &[RotaryBlock] {
    &self.blocks
  }

  /// The stack applied to `x` `[W, n, d]` at `positions` `[W, n]`, with the additive key mask `[W, 1, 1, n]`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, positions: &Tensor<2>, mask: &Tensor<4>, cx: &DropCx<'_>) -> Tensor<3> {
    self.forward_held(x, positions, mask, cx, &Constants::unheld())
  }

  /// [`forward`](Self::forward) with the rotary frequencies and the dropout element steps held by `constants`.
  pub(crate) fn forward_held(
    &self,
    x: Tensor<3>,
    positions: &Tensor<2>,
    mask: &Tensor<4>,
    cx: &DropCx<'_>,
    constants: &Constants,
  ) -> Tensor<3> {
    let Some(first) = self.blocks.first() else {
      return ln(&self.norm, x);
    };
    let head = first.head_width();
    let frequencies = constants.frequencies(head, positions.dtype(), &positions.device());
    let rotation = Rotation::from_frequencies(positions, &frequencies, head, float_dtype(&x));
    let x = self.blocks.iter().fold(x, |x, block| {
      block.forward_rotated_held(x, &rotation, mask, cx, constants)
    });

    ln(&self.norm, x)
  }
}
