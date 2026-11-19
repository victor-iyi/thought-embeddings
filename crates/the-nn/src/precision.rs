//! The one place a parameter meets an activation: `lin` and `ln`, and the dtype rules every block follows.
//!
//! A model never calls `nn::Linear::forward` or `nn::LayerNorm::forward`: on a half-precision input `Linear` panics,
//! `LayerNorm` panics on bf16, and a matrix product of two dtypes can return wrong values with no error on a GPU. Here
//! the f32 master parameter is cast to the activation's dtype (free when they already match), layer-norm statistics
//! are computed in f32, and operand dtypes are checked in debug builds.

use burn::module::Param;
use burn::nn::{Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::module::{layer_norm, linear};
use burn::tensor::{DType, Device, FloatDType, Tensor};

/// The errors of the `precision` module.
#[derive(Debug, thiserror::Error)]
pub enum PrecisionError {}

// PyTorch's and Burn's default, and the Python system's: every norm of the models uses it.
/// The epsilon inside the root of every layer norm the models build.
pub const LN_EPSILON: f64 = 1e-5;

/// Applies `layer` to `x`: `x W + b`, with the f32 master weights cast to `x`'s dtype.
///
/// # Panics
///
/// In a debug build, if a master parameter is not f32 or `x` is not a float dtype; and when the last axis of `x` is
/// not the layer's input width.
///
/// # Examples
///
/// ```
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let layer = the_nn::precision::linear_layer(2, 3, &device);
/// let y = the_nn::precision::lin(&layer, Tensor::<2>::ones([4, 2], &device));
///
/// assert_eq!(y.dims(), [4, 3]);
/// ```
#[must_use]
pub fn lin<const D: usize>(layer: &Linear, x: Tensor<D>) -> Tensor<D> {
  let dtype = float_dtype(&x);
  let weight = master(&layer.weight).cast(dtype);
  let bias = layer.bias.as_ref().map(|bias| master(bias).cast(dtype));

  debug_assert_eq!(
    weight.dtype(),
    x.dtype(),
    "lin: the weight and the activation differ in dtype"
  );

  linear(x, weight, bias)
}

/// Applies `layer` to `x` with its statistics in at least f32, the result in `x`'s dtype.
///
/// The layer's epsilon is [`LN_EPSILON`]: every norm the models use is built by [`norm_layer`] with it (Burn keeps a
/// layer's own epsilon private).
///
/// # Panics
///
/// In a debug build, if a master parameter is not f32 or `x` is not a float dtype; and when the last axis of `x` is
/// not the layer's width.
///
/// # Examples
///
/// ```
/// use burn::tensor::{Device, Tensor};
///
/// let device = Device::flex();
/// let layer = the_nn::precision::norm_layer(3, &device);
/// let y = the_nn::precision::ln(&layer, Tensor::<2>::from_floats([[1.0, 2.0, 3.0]], &device));
///
/// let values: Vec<f32> = y.into_data().try_to_vec().expect("f32 data");
/// assert!(values[0] < 0.0 && values[1].abs() < 1e-6 && values[2] > 0.0);
/// ```
#[must_use]
pub fn ln<const D: usize>(layer: &LayerNorm, x: Tensor<D>) -> Tensor<D> {
  let dtype = float_dtype(&x);
  let wide = reduce_dtype(dtype);
  let gamma = master(&layer.gamma).cast(wide);
  let beta = layer.beta.as_ref().map(|beta| master(beta).cast(wide));
  let x = x.cast(wide);

  debug_assert_eq!(
    gamma.dtype(),
    x.dtype(),
    "ln: the scale and the activation differ in dtype"
  );

  layer_norm(x, gamma, beta, LN_EPSILON).cast(dtype)
}

/// The matrix product of two activations, which must share a dtype.
///
/// # Panics
///
/// In a debug build, if the two dtypes differ: a product of two dtypes can return wrong values with no error on a
/// GPU backend.
#[must_use]
pub fn matmul<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
  debug_assert_eq!(a.dtype(), b.dtype(), "matmul: the operands differ in dtype");

  a.matmul(b)
}

/// The dtype reductions run in for activations of `dtype`: f64 stays f64, anything narrower widens to f32.
///
/// Softmax, layer-norm statistics and pooling run in it, so a half-precision activation never sums in half.
#[must_use]
pub const fn reduce_dtype(dtype: FloatDType) -> FloatDType {
  match dtype {
    FloatDType::F64 => FloatDType::F64,
    _ => FloatDType::F32,
  }
}

/// The float dtype of `x`.
///
/// # Panics
///
/// In a debug build, if `x` holds no float dtype Burn can compute in.
#[must_use]
pub fn float_dtype<const D: usize>(x: &Tensor<D>) -> FloatDType {
  let dtype = x.dtype();

  debug_assert!(
    matches!(dtype, DType::F64 | DType::F32 | DType::F16 | DType::BF16),
    "an activation of dtype {dtype:?}"
  );

  dtype.into()
}

/// A `Linear` from `inputs` to `outputs` with a bias, made without drawing from Burn's generator: its zeros are
/// replaced by [`init::fill`](crate::init::fill).
#[must_use]
pub fn linear_layer(inputs: usize, outputs: usize, device: &Device) -> Linear {
  LinearConfig::new(inputs, outputs)
    .with_initializer(Initializer::Zeros)
    .init(device)
}

/// A `LayerNorm` of `width` with [`LN_EPSILON`], the only epsilon [`ln`] applies.
#[must_use]
pub fn norm_layer(width: usize, device: &Device) -> LayerNorm {
  LayerNormConfig::new(width).with_epsilon(LN_EPSILON).init(device)
}

/// A parameter's value, checked in debug builds to be the f32 master the optimiser keeps.
fn master<const D: usize>(param: &Param<Tensor<D>>) -> Tensor<D> {
  let value = param.val();

  debug_assert_eq!(value.dtype(), DType::F32, "a master parameter is not f32");

  value
}
