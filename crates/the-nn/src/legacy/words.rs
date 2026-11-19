//! The word transformer: pre-norm rotary layers over the word slots of a reading, then a final norm.

use burn::module::Module;
use burn::nn::{LayerNorm, Linear};
use burn::tensor::activation::gelu;
use burn::tensor::{Device, Tensor};

use super::Attention;
use crate::blocks::Rotation;
use crate::config::StackConfig;
use crate::dropout::{DropCx, HashDropout};
use crate::error::NnError;
use crate::precision::{float_dtype, lin, linear_layer, ln, norm_layer};

/// `fc2(dropout(gelu(fc1(x))))`: the Python model's `mlp` sequence, its maps renamed from `0` and `3`.
#[derive(Module, Debug)]
pub struct Mlp {
  /// The map out to four times the width.
  pub(crate) fc1: Linear,
  /// The map back.
  pub(crate) fc2: Linear,
  /// Dropout between the two maps.
  pub(crate) drop: HashDropout,
}

/// One pre-norm layer:
///
/// ```text
/// x = x + drop_a(attn(norm1 x))
/// x = x + drop_m(mlp(norm2 x))
/// ```
///
/// The Python layer applies one dropout module at both places, which draws a new mask each time; here each place has
/// its own site, so the two masks differ as they do there.
#[derive(Module, Debug)]
pub struct WordLayer {
  /// The norm before the attention.
  pub(crate) norm1: LayerNorm,
  /// Rotary attention over the slots, masked by the key mask.
  pub(crate) attn: Attention,
  /// The norm before the feed-forward maps.
  pub(crate) norm2: LayerNorm,
  /// The feed-forward maps.
  pub(crate) mlp: Mlp,
  /// Dropout on the attention's output.
  pub(crate) attn_drop: HashDropout,
  /// Dropout on the feed-forward output.
  pub(crate) mlp_drop: HashDropout,
}

impl WordLayer {
  /// The dropout sites one layer uses: the attention weights, its output, inside and after the feed-forward maps.
  pub const SITES: u32 = 4;

  /// A layer of `width` with `heads` heads, dropping at `rate` at the [`SITES`](Self::SITES) sites from `site`.
  ///
  /// # Errors
  ///
  /// The errors of [`Attention::new`].
  pub fn new(width: usize, heads: usize, rate: f64, site: u32, device: &Device) -> Result<Self, NnError> {
    Ok(Self {
      norm1: norm_layer(width, device),
      attn: Attention::new(width, heads, rate, site, device)?,
      norm2: norm_layer(width, device),
      mlp: Mlp {
        fc1: linear_layer(width, 4 * width, device),
        fc2: linear_layer(4 * width, width, device),
        drop: HashDropout::new(site + 2, rate)?,
      },
      attn_drop: HashDropout::new(site + 1, rate)?,
      mlp_drop: HashDropout::new(site + 3, rate)?,
    })
  }

  /// `[B, L, H]`: the layer over `x`, turned by `rotation` and masked by the additive key mask `[B, 1, 1, L]`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, rotation: &Rotation, mask: &Tensor<4>, cx: &DropCx<'_>) -> Tensor<3> {
    let attended = self
      .attn
      .forward(ln(&self.norm1, x.clone()), Some(rotation), Some(mask), cx);
    let x = x + self.attn_drop.forward(attended, cx);
    let hidden = self
      .mlp
      .drop
      .forward(gelu(lin(&self.mlp.fc1, ln(&self.norm2, x.clone()))), cx);

    x + self.mlp_drop.forward(lin(&self.mlp.fc2, hidden), cx)
  }
}

/// The word layers and the final norm.
#[derive(Module, Debug)]
pub struct WordStack {
  /// The layers, in order.
  pub(crate) layers: Vec<WordLayer>,
  /// The final norm.
  pub(crate) norm: LayerNorm,
}

impl WordStack {
  /// The stack `config` describes, dropping at `rate` from site `site`, [`WordLayer::SITES`] sites per layer.
  ///
  /// # Errors
  ///
  /// The errors of [`StackConfig::validate`] and [`WordLayer::new`].
  pub fn new(config: &StackConfig, rate: f64, site: u32, device: &Device) -> Result<Self, NnError> {
    config.validate("words")?;

    let width = config.width as usize;
    let layers = (0..config.layers)
      .map(|layer| {
        WordLayer::new(
          width,
          config.heads as usize,
          rate,
          site + layer * WordLayer::SITES,
          device,
        )
      })
      .collect::<Result<Vec<_>, _>>()?;

    Ok(Self {
      layers,
      norm: norm_layer(width, device),
    })
  }

  // The same loop as `RotaryStack::forward`, kept apart: its layers are another type, with the checkpoint's own
  // names and the attention-weight dropout, and a trait shared for one fold would cost more than these lines.
  /// `[B, L, H]`: the stack over `x` `[B, L, H]` at `positions` `[B, L]`, masked by the key mask `[B, 1, 1, L]`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, positions: &Tensor<2>, mask: &Tensor<4>, cx: &DropCx<'_>) -> Tensor<3> {
    let Some(first) = self.layers.first() else {
      return ln(&self.norm, x);
    };
    let rotation = Rotation::new(positions, first.attn.head_width(), float_dtype(&x));
    let x = self
      .layers
      .iter()
      .fold(x, |x, layer| layer.forward(x, &rotation, mask, cx));

    ln(&self.norm, x)
  }
}
