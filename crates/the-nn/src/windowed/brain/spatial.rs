//! Position-conditioned spatial attention: each virtual channel is a softmax over the sensors of a learned function
//! of the sensors' 2D positions, written in Fourier features; sensors near one random point drop out in training.

use burn::module::{Module, Param};
use burn::tensor::activation::softmax;
use burn::tensor::{Device, Tensor, TensorData};

use super::augment::uniform;
use crate::blocks::MASKED;
use crate::dropout::{DropCx, Mode};
use crate::precision::{float_dtype, matmul, reduce_dtype};

/// The smallest span a projected axis is divided by, so a montage whose sensors share a coordinate stays finite.
const SPAN_FLOOR: f64 = 1e-9;

/// Each sensor's direction projected to the plane and scaled into `[0, 1]^2`, one axis at a time.
///
/// The projection is azimuthal and equidistant from the vertex (`+z`): a sensor at polar angle `theta` and azimuth
/// `phi` lands at `theta (cos phi, sin phi)`, as a topographic map draws a cap.
///
/// # Examples
///
/// ```
/// use the_nn::windowed::positions_2d;
///
/// let points = positions_2d(&[[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]);
///
/// let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() < 1e-12 && (a[1] - b[1]).abs() < 1e-12;
///
/// // `sin(pi)` is not exactly 0 in floating point, so the points are compared to within rounding.
/// assert!(near(points[0], [0.5, 0.0]));
/// assert!(near(points[1], [1.0, 0.0]));
/// assert!(near(points[2], [0.0, 0.0]));
/// assert!(near(points[3], [0.5, 1.0]));
/// ```
#[must_use]
pub fn positions_2d(xyz: &[[f64; 3]]) -> Vec<[f64; 2]> {
  let flat: Vec<[f64; 2]> = xyz
    .iter()
    .map(|&[x, y, z]| {
      let norm = (x * x + y * y + z * z).sqrt().max(SPAN_FLOOR);
      let theta = (z / norm).clamp(-1.0, 1.0).acos();
      let phi = y.atan2(x);

      [theta * phi.cos(), theta * phi.sin()]
    })
    .collect();

  let bounds = |axis: usize| {
    flat
      .iter()
      .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), point| {
        (low.min(point[axis]), high.max(point[axis]))
      })
  };
  let axes = [bounds(0), bounds(1)];

  flat
    .iter()
    .map(|point| {
      [0, 1].map(|axis| {
        let (low, high) = axes[axis];
        let span = high - low;

        if span < SPAN_FLOOR {
          0.5
        } else {
          (point[axis] - low) / span
        }
      })
    })
    .collect()
}

/// `[C, 2 K^2]`: the Fourier features of each point, `cos(2 pi (k x + l y))` for every `k, l < K`, then the sines.
///
/// # Examples
///
/// ```
/// use the_nn::windowed::fourier_features;
///
/// let features = fourier_features(&[[0.0, 0.0], [0.25, 0.0]], 2);
///
/// assert_eq!(features.len(), 2 * 8);
/// assert_eq!(&features[..4], &[1.0, 1.0, 1.0, 1.0]);
/// assert!(features[8 + 2].abs() < 1e-6, "cos(pi / 2) at k = 1, l = 0");
/// ```
#[must_use]
pub fn fourier_features(points: &[[f64; 2]], frequencies: usize) -> Vec<f32> {
  let pairs = frequencies * frequencies;
  let mut out = Vec::with_capacity(points.len() * 2 * pairs);

  for &[x, y] in points {
    let phases: Vec<f64> = (0..pairs)
      .map(|pair| {
        #[expect(clippy::cast_precision_loss, reason = "a frequency is at most MAX_FOURIER")]
        let (k, l) = ((pair / frequencies) as f64, (pair % frequencies) as f64);

        std::f64::consts::TAU * (k * x + l * y)
      })
      .collect();

    #[expect(
      clippy::cast_possible_truncation,
      reason = "the features are stored as f32, as every weight is"
    )]
    out.extend(phases.iter().map(|phase| phase.cos() as f32));
    #[expect(
      clippy::cast_possible_truncation,
      reason = "the features are stored as f32, as every weight is"
    )]
    out.extend(phases.iter().map(|phase| phase.sin() as f32));
  }

  out
}

/// `[N, C, T] -> [N, D1, T]`: `y_j = sum_c softmax_c(z_j(c)) x_c`, `z_j(c) = basis[c] . weight[:, j]`.
///
/// `basis` is the sensors' constant Fourier features, carried with the weights and never trained; `points` are the
/// sensors' 2D positions, a constant in no weight file. In training, every sensor within `radius` of one point drawn
/// per window is masked out of that window's softmax.
#[derive(Module, Debug)]
pub struct SpatialAttention {
  /// `[C, 2 K^2]`: the sensors' Fourier features; never trained.
  pub basis: Param<Tensor<2>>,
  /// `[2 K^2, D1]`: each virtual channel's Fourier coefficients.
  pub(crate) weight: Param<Tensor<2>>,
  /// `[C, 2]`: the sensors' positions in the unit square; a constant.
  pub(crate) points: Tensor<2>,
  /// The radius of the sensors dropped around a window's point.
  pub(crate) radius: f64,
  /// The site whose draws place the points.
  pub(crate) site: u32,
}

impl SpatialAttention {
  /// The attention over the sensors at `points` into `virtual_channels`, with `frequencies` per axis, dropping
  /// within `radius` at `site`; the coefficients are zero until [`init::fill`](crate::init::fill).
  #[must_use]
  pub fn new(
    points: &[[f64; 2]],
    frequencies: usize,
    virtual_channels: usize,
    radius: f64,
    site: u32,
    device: &Device,
  ) -> Self {
    let channels = points.len();
    let features = 2 * frequencies * frequencies;
    let basis = TensorData::new(fourier_features(points, frequencies), [channels, features]);

    #[expect(
      clippy::cast_possible_truncation,
      reason = "positions in the unit square, stored as f32"
    )]
    let flat: Vec<f32> = points
      .iter()
      .flat_map(|point| point.map(|value| value as f32))
      .collect();

    Self {
      basis: Param::from_tensor(Tensor::from_data(basis, device)).set_require_grad(false),
      weight: Param::from_tensor(Tensor::zeros([features, virtual_channels], device)),
      points: Tensor::from_data(TensorData::new(flat, [channels, 2]), device),
      radius,
      site,
    }
  }

  /// The number of sensors.
  #[must_use]
  pub fn channels(&self) -> usize {
    self.basis.lazy_shape()[0]
  }

  /// The number of values the constant features hold; the learned parameters exclude them.
  #[must_use]
  pub fn constant_values(&self) -> usize {
    self.basis.lazy_shape().num_elements()
  }

  /// `[D1, C]`: each virtual channel's scores over the sensors, in `wide`.
  fn scores(&self, wide: burn::tensor::FloatDType) -> Tensor<2> {
    matmul(self.basis.val().cast(wide), self.weight.val().cast(wide)).transpose()
  }

  /// `[N, D1, T]`: the virtual channels of `x` `[N, C, T]`; the windows are the rows of `cx`.
  #[must_use]
  pub fn forward(&self, x: Tensor<3>, cx: &DropCx<'_>) -> Tensor<3> {
    let [windows, channels, _] = x.dims();
    let dtype = float_dtype(&x);
    let wide = reduce_dtype(dtype);
    let scores = self.scores(wide);
    let [virtual_channels, _] = scores.dims();

    let weights = if cx.mode == Mode::Train && self.radius > 0.0 {
      let point = uniform(cx, self.site, 2).cast(wide).reshape([windows, 1, 2]);
      let points = self.points.clone().cast(wide).reshape([1, channels, 2]);
      let distance = (points.expand([windows, channels, 2]) - point.expand([windows, channels, 2]))
        .square()
        .sum_dim(2)
        .reshape([windows, 1, channels]);
      let dropped = distance
        .lower_elem(self.radius * self.radius)
        .float()
        .mul_scalar(MASKED);

      softmax(
        scores
          .reshape([1, virtual_channels, channels])
          .expand([windows, virtual_channels, channels])
          + dropped,
        2,
      )
    } else {
      softmax(scores, 1)
        .reshape([1, virtual_channels, channels])
        .expand([windows, virtual_channels, channels])
    };

    matmul(weights.cast(dtype), x)
  }
}
