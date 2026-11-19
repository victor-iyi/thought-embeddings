//! The montage projection: spatial filters made from the spherical harmonics of each channel's position, never from
//! a channel index, so one set of weights runs on any montage.

use burn::module::{Module, Param};
use burn::tensor::{Device, FloatDType, Tensor};

use super::EncoderError;
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::precision::{float_dtype, matmul};

/// Spatial filters as functions of electrode position: `A = (Y diag(exp g)) P`, applied as `x A * gain`.
///
/// `Y [C, H]` holds the real spherical harmonics of each channel's direction: a constant made on the host, not a
/// parameter, and replaced whole when the encoder meets another montage ([`rebase`](Self::rebase)). `g` holds one
/// learned log-gain per degree, shared by that degree's `2 l + 1` functions, and `P [H, K]` mixes the scaled basis
/// into `K` filters. The gain per window, `C / good`, comes from the fit (`FitOp::gain`), so a recording with bad
/// channels keeps its total power.
#[derive(Module, Debug)]
pub struct MontageProjection {
  /// `[C, H]` f32: the montage's basis, rounded once from the host's f64 values. Not a parameter.
  pub(crate) basis: Tensor<2>,
  /// `[degree + 1]`: one log-gain per harmonic degree.
  pub(crate) log_gain: Param<Tensor<1>>,
  /// `[H, K]`: the mix of basis functions into filters.
  pub(crate) mix: Param<Tensor<2>>,
  /// The highest harmonic degree of the basis.
  pub(crate) degree: u32,
}

impl MontageProjection {
  /// A projection of `montage` into `filters` filters; its parameters start at zero until
  /// [`init::fill`](crate::init::fill).
  #[must_use]
  pub fn new(montage: &MontageBasis, filters: usize, device: &Device) -> Self {
    Self {
      basis: montage.tensor(device),
      log_gain: Param::from_tensor(Tensor::zeros([montage.degree as usize + 1], device)),
      mix: Param::from_tensor(Tensor::zeros([montage.width(), filters], device)),
      degree: montage.degree,
    }
  }

  /// The channels of the montage the basis was made for, `C`.
  #[must_use]
  pub fn channels(&self) -> usize {
    self.basis.dims()[0]
  }

  /// The same parameters over `montage`'s basis: a montage of any size runs the same weights.
  ///
  /// # Errors
  ///
  /// [`EncoderError::Degree`] when `montage` was made to another degree than the projection's.
  pub fn rebase(mut self, montage: &MontageBasis) -> Result<Self, NnError> {
    if montage.degree != self.degree {
      return Err(
        EncoderError::Degree {
          montage: montage.degree,
          config: self.degree,
        }
        .into(),
      );
    }

    self.basis = montage.tensor(&self.basis.device());

    Ok(self)
  }

  /// `A [C, K]` in `dtype`: the filters of this montage, computed once per step and shared by its tiles.
  ///
  /// The parameters are cast to `dtype` before any arithmetic, so an f64 pass computes the exponential in f64.
  #[must_use]
  pub fn filters(&self, dtype: FloatDType) -> Tensor<2> {
    let gains = self.log_gain.val().cast(dtype).exp();

    // Each degree's gain repeats over its 2 l + 1 functions; an expand's gradient is a sum, never a scatter.
    let per_function = (0..=self.degree as usize)
      .map(|degree| gains.clone().narrow(0, degree, 1).expand([2 * degree + 1]))
      .collect();
    let per_function = Tensor::cat(per_function, 0);
    let [_, width] = self.basis.dims();
    let scaled = self.basis.clone().cast(dtype) * per_function.reshape([1, width]);

    matmul(scaled, self.mix.val().cast(dtype))
  }

  /// `[W, T, K]`: the samples `x` `[W, T, C]` through `filters` `[C, K]`, each window scaled by its `gain` `[W]`.
  ///
  /// # Panics
  ///
  /// When the last axis of `x` is not the rows of `filters`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, filters: &Tensor<2>, gain: Tensor<1>) -> Tensor<3> {
    let [windows, samples, channels] = x.dims();
    let [_, outputs] = filters.dims();
    let dtype = float_dtype(&x);
    let projected = matmul(x.reshape([windows * samples, channels]), filters.clone());

    projected.reshape([windows, samples, outputs]) * gain.cast(dtype).reshape([windows, 1, 1])
  }
}
