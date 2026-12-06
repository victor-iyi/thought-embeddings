//! The noise control: every recorded sample of a window replaced by keyed noise of the same shape, near a standard
//! Gaussian, so a model trained and tested on it reads no brain data and scores what the rest of the pipeline gives.

use burn::tensor::{Bool, Int, Tensor};

use crate::dropout::device_mask;
use crate::precision::float_dtype;

/// The dropout site the noise draws at: far past every site a model numbers from 0.
pub const NOISE_SITE: u32 = u32::MAX - 1;

// Eight fair bits sum to a binomial of mean 4 and variance 2: nine levels, close enough to a Gaussian for a control
// whose only promise is that it carries no brain data, at an eighth of the draws of a 64-bit Box-Muller pair.
/// The fair bits summed into one noise value.
const BITS: usize = 8;

// The draw holds `BITS` integers per sample while it runs; this many windows a draw keeps that under a few hundred
// MiB for a window of a few thousand samples.
/// The most windows one draw covers.
const WINDOWS_PER_DRAW: usize = 64;

/// `[N, T, C]`: keyed noise of `x`'s shape and dtype, zero where `valid` `[N, T]` is false; window `n` drawn from
/// `keys[n]` under `seed` alone, so a window has the same noise at every step and in every pass.
///
/// # Examples
///
/// ```
/// use burn::tensor::{Device, Int, Tensor, TensorData};
/// use the_nn::windowed::noise_like;
///
/// let device = Device::flex();
/// let x = Tensor::<3>::ones([2, 4, 3], &device);
/// let valid = Tensor::<2, Int>::from_data(TensorData::new(vec![1, 1, 1, 0, 1, 1, 1, 1], [2, 4]), &device).bool();
/// let keys = Tensor::<1, Int>::from_data(TensorData::new(vec![7, 8], [2]), &device);
///
/// let noise: Vec<f32> = noise_like(&x, &valid, &keys, 3).into_data().to_vec().expect("f32 data");
///
/// assert!(noise[9..12].iter().all(|value| *value == 0.0), "no noise where nothing was recorded");
/// assert_eq!(noise, noise_like(&x, &valid, &keys, 3).into_data().to_vec::<f32>().expect("f32 data"));
/// ```
#[must_use]
pub fn noise_like(x: &Tensor<3>, valid: &Tensor<2, Bool>, keys: &Tensor<1, Int>, seed: u64) -> Tensor<3> {
  let [windows, samples, channels] = x.dims();

  if windows == 0 {
    return x.zeros_like();
  }

  let dtype = float_dtype(x);
  let scale = std::f64::consts::FRAC_1_SQRT_2;

  #[expect(clippy::cast_precision_loss, reason = "BITS is 8")]
  let mean = BITS as f64 / 2.0;

  // Each draw is its own run of windows, so the noise does not depend on how many draws there are.
  let parts: Vec<Tensor<3>> = (0..windows)
    .step_by(WINDOWS_PER_DRAW)
    .map(|start| {
      let end = (start + WINDOWS_PER_DRAW).min(windows);
      let bits = device_mask(
        seed,
        NOISE_SITE,
        0,
        &keys.clone().slice(start..end),
        [samples * channels, BITS],
        0.5,
      );

      bits
        .int()
        .sum_dim(2)
        .float()
        .sub_scalar(mean)
        .mul_scalar(scale)
        .reshape([end - start, samples, channels])
    })
    .collect();

  let recorded = valid
    .clone()
    .float()
    .reshape([windows, samples, 1])
    .expand([windows, samples, channels]);

  (Tensor::cat(parts, 0) * recorded).cast(dtype)
}
