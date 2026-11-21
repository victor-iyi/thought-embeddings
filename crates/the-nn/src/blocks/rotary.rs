//! The rotary turn of queries and keys: each pair of channels of a head turns by the token's position times its
//! frequency, so a query and a key score as a function of their distance alone.

use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};
use the_kernels::oracle::ROTARY_BASE;

/// The cosines and sines of every token's angles, computed once per stack and shared by its blocks.
#[derive(Clone, Debug)]
pub struct Rotation {
  /// `[W, 1, n, rot / 2]`.
  cos: Tensor<4>,
  /// `[W, 1, n, rot / 2]`.
  sin: Tensor<4>,
  /// The width of a head.
  head: usize,
}

impl Rotation {
  /// The rotation of heads of width `head` at `positions` `[W, n]`, in `dtype`.
  ///
  /// Pair `i` (channel `i` with channel `i + rot / 2`, `rot` the even part of `head`) turns by `position *
  /// 10000^(-2i / rot)`. The frequencies are computed on the host in f64 and the angles on the device in the
  /// positions' dtype; the tables are then cast to `dtype`.
  #[must_use]
  pub fn new(positions: &Tensor<2>, head: usize, dtype: FloatDType) -> Self {
    let frequencies = frequency_table(head, positions.dtype(), &positions.device());

    Self::from_frequencies(positions, &frequencies, head, dtype)
  }

  /// [`new`](Self::new) with the `[head / 2]` frequency table uploaded already, in the positions' dtype.
  pub(crate) fn from_frequencies(
    positions: &Tensor<2>,
    frequencies: &Tensor<1>,
    head: usize,
    dtype: FloatDType,
  ) -> Self {
    let [windows, tokens] = positions.dims();
    let half = head / 2;
    let angles = positions.clone().reshape([windows, 1, tokens, 1]) * frequencies.clone().reshape([1, 1, 1, half]);

    Self {
      cos: angles.clone().cos().cast(dtype),
      sin: angles.sin().cast(dtype),
      head,
    }
  }

  /// `x` `[W, heads, n, head]` with each head's channel pairs turned by their angles; an odd last channel stays.
  #[must_use]
  pub fn apply(&self, x: Tensor<4>) -> Tensor<4> {
    let [windows, heads, tokens, head] = x.dims();
    let half = self.head / 2;

    debug_assert_eq!(
      head, self.head,
      "a rotation of heads of width {} applied to width {head}",
      self.head
    );

    if half == 0 {
      return x;
    }

    let first = x.clone().slice([0..windows, 0..heads, 0..tokens, 0..half]);
    let second = x.clone().slice([0..windows, 0..heads, 0..tokens, half..2 * half]);
    let turned = vec![
      first.clone() * self.cos.clone() - second.clone() * self.sin.clone(),
      second * self.cos.clone() + first * self.sin.clone(),
    ];
    let turned = if head % 2 == 1 {
      [turned, vec![x.slice([0..windows, 0..heads, 0..tokens, head - 1..head])]].concat()
    } else {
      turned
    };

    Tensor::cat(turned, 3)
  }
}

/// `[head / 2]`: [`frequencies`] of `head`, made on the host in f64 and uploaded in `dtype` on `device`.
pub(crate) fn frequency_table(head: usize, dtype: DType, device: &Device) -> Tensor<1> {
  Tensor::<1>::from_data(TensorData::new(frequencies(head), [head / 2]), (device, dtype))
}

/// The frequency of each channel pair of a head of width `head`, `10000^(-2i / rot)` in f64, `rot` the even part of
/// `head`: the one table the device forward and the ONNX export both turn by.
pub(crate) fn frequencies(head: usize) -> Vec<f64> {
  let half = head / 2;

  #[expect(clippy::cast_precision_loss, reason = "head widths are small integers, exact in f64")]
  let values = (0..half)
    .map(|pair| ROTARY_BASE.powf(-((2 * pair) as f64) / ((2 * half) as f64)))
    .collect();

  values
}
