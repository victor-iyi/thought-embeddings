//! Keyed draws for the brain front end's training-time changes: uniform numbers from the dropout's own hash, a time
//! shift and a gain per channel.

use burn::tensor::{Int, Tensor, TensorData};

use crate::dropout::{DropCx, device_mask};
use crate::precision::float_dtype;

/// The bits one uniform number is made of.
const BITS: usize = 16;

/// `[rows, count]` uniform numbers in `[0, 1)`, a pure function of the run's seed, the update, `site` and each row's
/// key: [`BITS`] keep-or-drop bits at rate one half, read as a binary fraction.
#[must_use]
pub(crate) fn uniform(cx: &DropCx<'_>, site: u32, count: usize) -> Tensor<2> {
  let [rows] = cx.keys.dims();
  let device = cx.keys.device();
  let bits = device_mask(cx.seed, site, cx.update, cx.keys, [count, BITS], 0.5).float();

  #[expect(clippy::cast_possible_truncation, clippy::cast_possible_wrap, reason = "BITS is 16")]
  let weights: Vec<f32> = (0..BITS).map(|bit| 0.5_f32.powi(bit as i32 + 1)).collect();
  let weights = Tensor::<1>::from_data(TensorData::new(weights, [BITS]), &device).reshape([1, 1, BITS]);

  (bits * weights.expand([rows, count, BITS]))
    .sum_dim(2)
    .reshape([rows, count])
}

/// `x` `[N, C, T]` with each window moved in time by a whole number of samples drawn in `[-largest, largest]`, zeros
/// where it moved in from outside.
#[must_use]
pub(crate) fn shift(x: Tensor<3>, largest: usize, cx: &DropCx<'_>, site: u32) -> Tensor<3> {
  let [windows, channels, samples] = x.dims();
  let dtype = float_dtype(&x);
  let device = x.device();
  let span = 2 * largest + 1;

  #[expect(clippy::cast_precision_loss, reason = "a shift is a few samples")]
  let moves = uniform(cx, site, 1).mul_scalar(span as f64).floor().int();

  #[expect(clippy::cast_possible_wrap, reason = "a window and a shift are far below 2^63")]
  let (end, largest) = (samples as i64, largest as i64);
  let times = Tensor::<1, Int>::arange(0..end, &device).reshape([1, samples]);
  let source = times.expand([windows, samples]) - moves.sub_scalar(largest).expand([windows, samples]);
  let inside = source
    .clone()
    .greater_equal_elem(0)
    .bool_and(source.clone().lower_elem(end))
    .float()
    .cast(dtype)
    .reshape([windows, 1, samples]);
  let index = source
    .clamp(0, end - 1)
    .reshape([windows, 1, samples])
    .expand([windows, channels, samples]);

  x.gather(2, index) * inside.expand([windows, channels, samples])
}

/// `x` `[N, C, T]` with each channel of each window multiplied by a gain drawn in `[1 - largest, 1 + largest]`.
#[must_use]
pub(crate) fn gain(x: Tensor<3>, largest: f64, cx: &DropCx<'_>, site: u32) -> Tensor<3> {
  let [windows, channels, samples] = x.dims();
  let dtype = float_dtype(&x);
  let gains = uniform(cx, site, channels)
    .mul_scalar(2.0 * largest)
    .add_scalar(1.0 - largest)
    .cast(dtype)
    .reshape([windows, channels, 1]);

  x * gains.expand([windows, channels, samples])
}
