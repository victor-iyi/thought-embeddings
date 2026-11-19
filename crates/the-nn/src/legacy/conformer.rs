//! The raw conformer: a temporal convolution across all electrodes, a pointwise one, post-norm transformer layers
//! over the samples of the window, a mean over time and a map to the word width.

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Initializer, LayerNorm, Linear, PaddingConfig1d};
use burn::tensor::activation::gelu;
use burn::tensor::module::conv1d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Tensor};

use super::{Attention, SpatialMixer};
use crate::dropout::{DropCx, HashDropout};
use crate::error::NnError;
use crate::precision::{float_dtype, lin, linear_layer, ln, norm_layer};

/// One post-norm layer, as PyTorch's `TransformerEncoderLayer` with GELU computes it:
///
/// ```text
/// x = norm1(x + dropout1(self_attn(x)))
/// x = norm2(x + dropout2(linear2(dropout(gelu(linear1(x))))))
/// ```
#[derive(Module, Debug)]
pub struct ConformerLayer {
  /// Attention over the samples, with no positions and no mask.
  pub(crate) self_attn: Attention,
  /// The feed-forward map out to four times the width.
  pub(crate) linear1: Linear,
  /// The feed-forward map back.
  pub(crate) linear2: Linear,
  /// The norm after the attention's residual.
  pub(crate) norm1: LayerNorm,
  /// The norm after the feed-forward residual.
  pub(crate) norm2: LayerNorm,
  /// Dropout on the attention's output.
  pub(crate) dropout1: HashDropout,
  /// Dropout inside the feed-forward maps.
  pub(crate) dropout: HashDropout,
  /// Dropout on the feed-forward output.
  pub(crate) dropout2: HashDropout,
}

impl ConformerLayer {
  /// The dropout sites one layer uses: the attention weights, its output, inside and after the feed-forward maps.
  pub const SITES: u32 = 4;

  /// A layer of `width` with `heads` heads, dropping at `rate` at the [`SITES`](Self::SITES) sites from `site`.
  ///
  /// # Errors
  ///
  /// The errors of [`Attention::new`].
  pub fn new(width: usize, heads: usize, rate: f64, site: u32, device: &Device) -> Result<Self, NnError> {
    Ok(Self {
      self_attn: Attention::new(width, heads, rate, site, device)?,
      linear1: linear_layer(width, 4 * width, device),
      linear2: linear_layer(4 * width, width, device),
      norm1: norm_layer(width, device),
      norm2: norm_layer(width, device),
      dropout1: HashDropout::new(site + 1, rate)?,
      dropout: HashDropout::new(site + 2, rate)?,
      dropout2: HashDropout::new(site + 3, rate)?,
    })
  }

  /// `[N, T, F]`: the layer over `x` `[N, T, F]`; the windows are the rows of `cx`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, cx: &DropCx<'_>) -> Tensor<3> {
    let attended = self.self_attn.forward(x.clone(), None, None, cx);
    let x = ln(&self.norm1, x + self.dropout1.forward(attended, cx));
    let hidden = self.dropout.forward(gelu(lin(&self.linear1, x.clone())), cx);

    ln(&self.norm2, x + self.dropout2.forward(lin(&self.linear2, hidden), cx))
  }
}

/// The conformer's layers, with no final norm.
#[derive(Module, Debug)]
pub struct ConformerStack {
  /// The layers, in order.
  pub(crate) layers: Vec<ConformerLayer>,
}

/// `[N, C, T] -> [N, H]`: the word vector of every window.
///
/// ```text
/// spatial_mixer(x) -> gelu(temporal(.)) -> gelu(spatial(.)) -> [N, T', F] -> norm -> layers -> mean over T' -> head
/// ```
///
/// The temporal convolution pads `k / 2` zeros on each side, so an odd kernel keeps the window's `T` samples.
#[derive(Module, Debug)]
pub struct RawConformer {
  /// The electrodes' code and the attention across them.
  pub(crate) spatial_mixer: SpatialMixer,
  /// The temporal convolution, `weight [F, C, k]`.
  pub(crate) temporal: Conv1d,
  /// The pointwise convolution, `weight [F, F, 1]`.
  pub(crate) spatial: Conv1d,
  /// The norm before the layers.
  pub(crate) norm: LayerNorm,
  /// The post-norm layers.
  pub(crate) transformer: ConformerStack,
  /// The map from the filters to the word width.
  pub(crate) head: Linear,
  /// The temporal kernel, `k`.
  pub(crate) kernel: usize,
}

impl RawConformer {
  /// A conformer behind `spatial_mixer`, from its electrodes through `filters` filters of a temporal kernel `kernel`
  /// and `layers` layers of `heads` heads to `width`, dropping at `rate` from site `site`.
  ///
  /// # Errors
  ///
  /// The errors of [`ConformerLayer::new`].
  #[expect(
    clippy::too_many_arguments,
    reason = "the sizes of the Python module, each named by its config"
  )]
  pub fn new(
    spatial_mixer: SpatialMixer,
    filters: usize,
    kernel: usize,
    layers: u32,
    heads: usize,
    width: usize,
    rate: f64,
    site: u32,
    device: &Device,
  ) -> Result<Self, NnError> {
    let convolution = |inputs: usize, kernel: usize| {
      Conv1dConfig::new(inputs, filters, kernel)
        .with_padding(PaddingConfig1d::Explicit(kernel / 2, kernel / 2))
        .with_initializer(Initializer::Zeros)
        .init(device)
    };
    let layers = (0..layers)
      .map(|layer| ConformerLayer::new(filters, heads, rate, site + layer * ConformerLayer::SITES, device))
      .collect::<Result<Vec<_>, _>>()?;

    Ok(Self {
      temporal: convolution(spatial_mixer.pos.channels(), kernel),
      spatial_mixer,
      spatial: convolution(filters, 1),
      norm: norm_layer(filters, device),
      transformer: ConformerStack { layers },
      head: linear_layer(filters, width, device),
      kernel,
    })
  }

  /// `[N, H]`: the word vector of each window of `x` `[N, C, T]`; the windows are the rows of `cx`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, cx: &DropCx<'_>) -> Tensor<2> {
    let [windows, _, _] = x.dims();
    let h = gelu(conv(&self.temporal, self.spatial_mixer.forward(x, cx), self.kernel / 2));
    let h = gelu(conv(&self.spatial, h, 0));
    let h = ln(&self.norm, h.swap_dims(1, 2));
    let h = self.transformer.layers.iter().fold(h, |h, layer| layer.forward(h, cx));
    let [_, _, filters] = h.dims();

    lin(&self.head, h.mean_dim(1).reshape([windows, filters]))
  }
}

/// `[N, F, T']`: `layer` over `x` `[N, C, T]` at stride 1 with `padding` zeros on each side, in `x`'s dtype.
fn conv(layer: &Conv1d, x: Tensor<3>, padding: usize) -> Tensor<3> {
  let dtype = float_dtype(&x);
  let weight = layer.weight.val().cast(dtype);
  let bias = layer.bias.as_ref().map(|bias| bias.val().cast(dtype));

  conv1d(x, weight, bias, ConvOptions::new([1], [padding], [1], 1))
}
