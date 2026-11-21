//! The spatial mixer: a learned spherical-harmonic code added to every electrode, then one pre-norm attention across
//! the electrodes, each electrode a token whose features are the window's samples.

use burn::module::{Module, Param};
use burn::nn::{LayerNorm, Linear};
use burn::tensor::{Device, FloatDType, Int, Tensor, TensorData};

use super::Attention;
use crate::dropout::DropCx;
use crate::error::NnError;
use crate::precision::{float_dtype, lin, linear_layer, ln, norm_layer, reduce_dtype};

/// `[C, T]`: `proj(harmonics * exp(log_scale)[degree of each column])`, the electrodes' positional code.
///
/// `harmonics` `[C, (degree + 1)^2]` is the electrodes' code: a constant basis computed from the frame's channel
/// positions, carried with the weights and never trained. Each degree has one learned gain, shared by its `2 l + 1`
/// columns.
#[derive(Module, Debug)]
pub struct HarmonicEncoding {
  /// `[C, H]`: the real spherical harmonics of each electrode; never trained.
  pub harmonics: Param<Tensor<2>>,
  /// `[degree + 1]`: the log of each degree's gain.
  pub(crate) log_scale: Param<Tensor<1>>,
  /// The map from the harmonics to the window's samples.
  pub(crate) proj: Linear,
  /// `[H]`: the degree of each harmonic column, made once on the device; a constant, in no weight file.
  pub(crate) degrees: Tensor<1, Int>,
  /// The highest degree.
  pub(crate) degree: usize,
}

impl HarmonicEncoding {
  /// The code of `channels` electrodes at `degree` into a width of `width`; every value is zero until the harmonics
  /// are set and [`init::fill`](crate::init::fill) runs.
  #[must_use]
  pub fn new(channels: usize, degree: usize, width: usize, device: &Device) -> Self {
    let side = degree + 1;

    #[expect(
      clippy::cast_possible_truncation,
      clippy::cast_possible_wrap,
      reason = "a degree is at most MAX_DEGREE, far inside i32"
    )]
    let columns: Vec<i32> = (0..=degree)
      .flat_map(|degree| std::iter::repeat_n(degree as i32, 2 * degree + 1))
      .collect();

    Self {
      harmonics: Param::from_tensor(Tensor::zeros([channels, side * side], device)).set_require_grad(false),
      log_scale: Param::from_tensor(Tensor::zeros([side], device)),
      proj: linear_layer(side * side, width, device),
      degrees: Tensor::from_data(TensorData::new(columns, [side * side]), device),
      degree,
    }
  }

  /// The number of electrodes.
  #[must_use]
  pub fn channels(&self) -> usize {
    self.harmonics.lazy_shape()[0]
  }

  /// The number of values the constant harmonics hold; the learned parameters exclude them.
  #[must_use]
  pub fn constant_values(&self) -> usize {
    self.harmonics.lazy_shape().num_elements()
  }

  /// `[C, T]`: the code of every electrode for activations of `dtype`, computed in f64 under f64 activations and in
  /// f32 otherwise.
  ///
  /// The harmonics and the gains are cast to that type before their product, so an f64 pass carries no f32 rounding
  /// of the code, and every narrower type keeps the f32 code.
  #[must_use]
  pub fn forward(&self, dtype: FloatDType) -> Tensor<2> {
    let compute = reduce_dtype(dtype);
    let [count] = self.degrees.dims();
    let gains = self.log_scale.val().cast(compute).exp().select(0, self.degrees.clone());

    lin(
      &self.proj,
      self.harmonics.val().cast(compute) * gains.reshape([1, count]),
    )
  }
}

/// `[N, C, T] -> [N, C, T]`: `x + code`, then `x + attention(norm(x))` across the electrodes, with no mask.
#[derive(Module, Debug)]
pub struct SpatialMixer {
  /// The electrodes' positional code.
  pub pos: HarmonicEncoding,
  /// The norm before the attention.
  pub(crate) norm: LayerNorm,
  /// The attention across electrodes.
  pub(crate) attn: Attention,
}

impl SpatialMixer {
  /// A mixer of `channels` electrodes over windows of `window` samples, with `heads` heads, dropping its attention
  /// weights at `rate` at `site`.
  ///
  /// # Errors
  ///
  /// The errors of [`Attention::new`].
  pub fn new(
    channels: usize,
    window: usize,
    degree: usize,
    heads: usize,
    rate: f64,
    site: u32,
    device: &Device,
  ) -> Result<Self, NnError> {
    Ok(Self {
      pos: HarmonicEncoding::new(channels, degree, window, device),
      norm: norm_layer(window, device),
      attn: Attention::new(window, heads, rate, site, device)?,
    })
  }

  /// `[N, C, T]`: the mixed windows `x` `[N, C, T]`; the windows are the rows of `cx`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, cx: &DropCx<'_>) -> Tensor<3> {
    let [_, channels, window] = x.dims();
    let dtype = float_dtype(&x);
    let code = self.pos.forward(dtype).cast(dtype).reshape([1, channels, window]);
    let x = x + code;

    x.clone() + self.attn.forward(ln(&self.norm, x), None, None, cx)
  }
}
