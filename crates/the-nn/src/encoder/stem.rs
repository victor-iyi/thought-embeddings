//! The stem: an unpadded strided convolution over time, GELU and a norm, and which of its tokens hold a sample.

use burn::module::Module;
use burn::nn::conv::{Conv1d, Conv1dConfig};
use burn::nn::{Initializer, LayerNorm, PaddingConfig1d};
use burn::tensor::activation::gelu;
use burn::tensor::module::conv1d;
use burn::tensor::ops::ConvOptions;
use burn::tensor::{Bool, Device, Tensor};

use crate::precision::{float_dtype, ln, norm_layer};

/// `[W, T, K] -> [W, n, d]`: a convolution over time of kernel `k` and stride `s` with no padding, GELU, a
/// `LayerNorm`.
///
/// The feed already holds the "same" padding inside each window (`(k - s) / 2` zero rows before the samples, the
/// rest after), so `T = s n + k - s` rows give exactly `n` tokens, and token `i` is centred on samples `s i` to
/// `s i + s - 1`. A token is valid when at least one of those `s` samples is.
#[derive(Module, Debug)]
pub struct Stem {
  /// The convolution, `weight [d, K, k]` and `bias [d]`.
  pub(crate) conv: Conv1d,
  /// The norm after the activation.
  pub(crate) norm: LayerNorm,
  /// The kernel, `k`.
  pub(crate) kernel: usize,
  /// The stride, `s`.
  pub(crate) stride: usize,
}

impl Stem {
  /// A stem from `inputs` filters to `width`, of kernel `kernel` and stride `stride`; its parameters start at zero
  /// (the norm at one) until [`init::fill`](crate::init::fill).
  #[must_use]
  pub fn new(inputs: usize, width: usize, kernel: usize, stride: usize, device: &Device) -> Self {
    Self {
      conv: Conv1dConfig::new(inputs, width, kernel)
        .with_stride(stride)
        .with_padding(PaddingConfig1d::Valid)
        .with_initializer(Initializer::Zeros)
        .init(device),
      norm: norm_layer(width, device),
      kernel,
      stride,
    }
  }

  /// The rows of padding before a window's first sample, `(k - s) / 2`.
  #[must_use]
  pub const fn lead(&self) -> usize {
    self.kernel.saturating_sub(self.stride) / 2
  }

  /// The rows a window of `tokens` tokens takes, padding included: `s n + k - s`.
  #[must_use]
  pub const fn rows_for(&self, tokens: usize) -> usize {
    (self.stride * tokens + self.kernel).saturating_sub(self.stride)
  }

  /// The tokens `rows` rows give: `(rows - k) / s + 1`, or none when `rows < k`.
  #[must_use]
  pub const fn tokens_for(&self, rows: usize) -> usize {
    if rows < self.kernel {
      0
    } else {
      (rows - self.kernel) / self.stride + 1
    }
  }

  /// `[W, n, d]`: the stem over `x` `[W, T, K]`, in `x`'s dtype.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
    let dtype = float_dtype(&x);
    let weight = self.conv.weight.val().cast(dtype);
    let bias = self.conv.bias.as_ref().map(|bias| bias.val().cast(dtype));
    let options = ConvOptions::new([self.stride], [0], [1], 1);
    let tokens = conv1d(x.swap_dims(1, 2), weight, bias, options).swap_dims(1, 2);

    ln(&self.norm, gelu(tokens))
  }

  /// `[W, n]`: which of `tokens` tokens hold at least one valid sample of `valid` `[W, T]`.
  ///
  /// # Panics
  ///
  /// When `valid` has fewer rows than `tokens` tokens take.
  #[must_use]
  pub fn token_valid(&self, valid: Tensor<2, Bool>, tokens: usize) -> Tensor<2, Bool> {
    let [windows, _] = valid.dims();
    let lead = self.lead();

    valid
      .slice([0..windows, lead..lead + tokens * self.stride])
      .reshape([windows, tokens, self.stride])
      .any_dim(2)
      .reshape([windows, tokens])
  }
}
