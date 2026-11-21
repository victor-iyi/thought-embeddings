//! `lin` and `ln` equal the stock layers in f32, a mixed-dtype call trips the assertion, and a cast graph passes
//! gradients to f32 leaves. The `blocks` module holds every block to the oracle in f32 and f64.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use burn::module::Module;
use burn::nn::{LayerNorm, Linear};
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};
use the_compute::ops::sum_all;
use the_nn::init::{Scheme, fill};
use the_nn::precision::{lin, linear_layer, ln, matmul, norm_layer};

mod common;

#[path = "precision/blocks.rs"]
mod blocks;

use common::uniform;

/// A map and a norm, as a block holds them.
#[derive(Module, Debug)]
struct Pair {
  /// A map from 6 to 4.
  map: Linear,
  /// A norm of width 6.
  norm: LayerNorm,
}

/// Maps drawn by fan-in, every other parameter uniform in (-0.5, 0.5), so norms and biases are not trivial.
fn scheme(path: &str) -> Scheme {
  if path.ends_with(".weight") {
    Scheme::FanIn
  } else {
    Scheme::Uniform { bound: 0.5 }
  }
}

/// The seed of this binary's inputs, the first argument of [`uniform`].
const SEED: u64 = 21;

/// `values` as f32, rounded once.
fn narrow(values: &[f64]) -> Vec<f32> {
  #[expect(
    clippy::cast_possible_truncation,
    reason = "test inputs are rounded to f32 once, on purpose"
  )]
  let narrowed = values.iter().map(|value| *value as f32).collect();

  narrowed
}

/// A filled pair on `device`.
fn pair(device: &Device) -> Pair {
  let pair = Pair {
    map: linear_layer(6, 4, device),
    norm: norm_layer(6, device),
  };

  fill(pair, 4, &scheme).expect("the pair fills")
}

/// An f32 input `[2, 3, 6]` with a large mean, the case that breaks half-precision statistics.
fn input(device: &Device) -> Tensor<3> {
  let values: Vec<f32> = narrow(&uniform(SEED, 1, 36, 3.0))
    .iter()
    .map(|value| value + 40.0)
    .collect();

  Tensor::from_data(TensorData::new(values, [2, 3, 6]), device)
}

/// The bits of a float tensor.
fn bits<const D: usize>(x: Tensor<D>) -> Vec<u32> {
  let values: Vec<f32> = x.into_data().try_to_vec().expect("f32 data");

  values.iter().map(|value| value.to_bits()).collect()
}

#[test]
fn lin_and_ln_equal_the_stock_layers_in_f32() {
  let device = Device::flex();
  let pair = pair(&device);
  let x = input(&device);

  assert_eq!(
    bits(lin(&pair.map, ln(&pair.norm, x.clone()))),
    bits(pair.map.forward(pair.norm.forward(x.clone())))
  );
  assert_eq!(bits(ln(&pair.norm, x.clone())), bits(pair.norm.forward(x.clone())));
  assert_eq!(
    bits(lin(&pair.map, x.clone().slice([0..1, 0..3, 0..6]).reshape([3, 6]))),
    { bits(pair.map.forward(x.slice([0..1, 0..3, 0..6]).reshape([3, 6]))) }
  );
}

#[test]
fn lin_and_ln_take_a_half_precision_activation_and_keep_its_dtype() {
  let device = Device::flex();
  let pair = pair(&device);
  let x = input(&device).cast(FloatDType::F16);

  let y = lin(&pair.map, ln(&pair.norm, x));

  assert_eq!(y.dtype(), DType::F16);
}

#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "matmul: the operands differ in dtype")]
fn a_mixed_dtype_product_trips_the_assertion() {
  let device = Device::flex();
  let a = Tensor::<2>::ones([2, 2], &device).cast(FloatDType::F16);
  let b = Tensor::<2>::ones([2, 2], &device);

  let _ = matmul(a, b);
}

#[test]
fn a_cast_graph_passes_gradients_to_f32_leaves() {
  let device = Device::flex().autodiff();
  let pair = pair(&device);
  let x = input(&device);

  let gradients = |dtype: FloatDType| {
    let y = lin(&pair.map, ln(&pair.norm, x.clone().cast(dtype))).cast(FloatDType::F32);
    let grads = sum_all(y * Tensor::<3>::ones([2, 3, 4], &device)).backward();

    let weight = pair.map.weight.val().grad(&grads).expect("the weight has a gradient");
    let gamma = pair.norm.gamma.val().grad(&grads).expect("the scale has a gradient");

    (weight.reshape([24]), gamma)
  };
  let (weight, gamma) = gradients(FloatDType::F16);
  let (weight_f32, gamma_f32) = gradients(FloatDType::F32);

  assert_eq!(weight.dtype(), DType::F32, "the leaf's gradient is f32");
  assert_eq!(gamma.dtype(), DType::F32, "the leaf's gradient is f32");

  for (half, full) in [(weight, weight_f32), (gamma, gamma_f32)] {
    let half: Vec<f32> = half.into_data().try_to_vec().expect("f32 data");
    let full: Vec<f32> = full.into_data().try_to_vec().expect("f32 data");
    let dot: f64 = half.iter().zip(&full).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
    let norm = |v: &[f32]| v.iter().map(|a| f64::from(*a).powi(2)).sum::<f64>().sqrt();
    let cosine = dot / (norm(&half) * norm(&full));
    println!("gradient cosine, f16 against f32: {cosine}");

    // f16 keeps 11 significant bits of the input; the cosines seen were 0.999999 (weight) and 0.99997 (scale).
    assert!(cosine > 0.999, "cosine {cosine}");
  }
}
