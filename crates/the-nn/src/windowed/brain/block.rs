//! A dilated residual block: two dilated convolutions, each normalised across channels and passed through GELU, the
//! second always residual and the first residual when the widths match, then a third convolution halved by a GLU.

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Initializer, LayerNorm, PaddingConfig1d};
use burn::tensor::activation::{gelu, sigmoid};
use burn::tensor::module::conv1d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Device, Tensor};

use crate::config::BrainConfig;
use crate::precision::{float_dtype, ln, norm_layer};

/// The dilation of every block's third convolution, the one the GLU halves.
const GLU_DILATION: usize = 2;

/// `[N, D_in, T] -> [N, D, T]`:
///
/// ```text
/// h = gelu(norm1(conv1(x)))            + x  when D_in = D
/// h = h + gelu(norm2(conv2(h)))
/// y = glu(conv3(h))                    conv3 to 2 D, halved
/// ```
///
/// Each convolution has kernel [`BrainConfig::KERNEL`] and pads its dilation on each side, so a window keeps its
/// `T` samples; the norms run across the channels at each sample.
#[derive(Module, Debug)]
pub struct DilatedBlock {
  /// The first dilated convolution, `weight [D, D_in, 3]`.
  pub(crate) conv1: Conv1d,
  /// The norm after it.
  pub(crate) norm1: LayerNorm,
  /// The second dilated convolution, `weight [D, D, 3]`.
  pub(crate) conv2: Conv1d,
  /// The norm after it.
  pub(crate) norm2: LayerNorm,
  /// The convolution the GLU halves, `weight [2 D, D, 3]`.
  pub(crate) conv3: Conv1d,
  /// The two dilations of `conv1` and `conv2`.
  pub(crate) dilations: [usize; 2],
}

impl DilatedBlock {
  /// Block `index` from `inputs` channels to `width`; its parameters are zero until [`init::fill`](crate::init::fill).
  #[must_use]
  pub fn new(index: u32, inputs: usize, width: usize, device: &Device) -> Self {
    let convolution = |inputs: usize, outputs: usize| {
      Conv1dConfig::new(inputs, outputs, BrainConfig::KERNEL)
        .with_padding(PaddingConfig1d::Valid)
        .with_initializer(Initializer::Zeros)
        .init(device)
    };

    Self {
      conv1: convolution(inputs, width),
      norm1: norm_layer(width, device),
      conv2: convolution(width, width),
      norm2: norm_layer(width, device),
      conv3: convolution(width, 2 * width),
      dilations: BrainConfig::dilations(index),
    }
  }

  /// `[N, D, T]`: the block over `x` `[N, D_in, T]`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    let [_, inputs, _] = x.dims();
    let [first, second] = self.dilations;
    let h = gelu(across(&self.norm1, conv(&self.conv1, x.clone(), first)));
    let [_, width, _] = h.dims();
    let h = if inputs == width { x + h } else { h };
    let h = h.clone() + gelu(across(&self.norm2, conv(&self.conv2, h, second)));
    let doubled = conv(&self.conv3, h, GLU_DILATION);
    let [windows, _, samples] = doubled.dims();
    let gate = doubled.clone().slice([0..windows, width..2 * width, 0..samples]);

    doubled.slice([0..windows, 0..width, 0..samples]) * sigmoid(gate)
  }
}

/// `[N, D, T]`: `layer` normalising `x` `[N, D, T]` across its channels at each sample.
fn across(layer: &LayerNorm, x: Tensor<3>) -> Tensor<3> {
  ln(layer, x.swap_dims(1, 2)).swap_dims(1, 2)
}

/// `[N, F, T]`: `layer` over `x` `[N, C, T]` at stride 1 and `dilation`, padded `dilation` zeros on each side, in
/// `x`'s dtype.
fn conv(layer: &Conv1d, x: Tensor<3>, dilation: usize) -> Tensor<3> {
  let dtype = float_dtype(&x);
  let weight = layer.weight.val().cast(dtype);
  let bias = layer.bias.as_ref().map(|bias| bias.val().cast(dtype));

  conv1d(x, weight, bias, ConvOptions::new([1], [dilation], [dilation], 1))
}
