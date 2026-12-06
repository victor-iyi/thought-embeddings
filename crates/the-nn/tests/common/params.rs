//! The parameter-level primitives every f64 oracle of the tests shares: a module's parameters by path, and the
//! `Linear`, `LayerNorm`, attentive pool and head that read them, each adding its work to a counter.

#![allow(
  dead_code,
  reason = "compiled into several test binaries; each uses a different part"
)]
#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::collections::HashMap;

use burn::module::Module;
use burn::store::{ModuleSnapshot, bridge};
use the_kernels::oracle::{Counter, attentive_pool, gelu, layer_norm, linear as affine};
use the_nn::precision::LN_EPSILON;

/// A module's float parameters by path, as f64; Burn's `Linear` maps as stored, `[in, out]`.
pub type Params = HashMap<String, Vec<f64>>;

/// The float parameters of `module` by path, as f64.
pub fn params<M: Module>(module: &M) -> Params {
  module
    .collect(None, None, false)
    .into_iter()
    .map(|tensor| {
      let name = tensor.name.clone();
      let values: Vec<f32> = bridge::into_data(tensor)
        .expect("readable")
        .try_to_vec()
        .expect("f32 data");

      (name, values.into_iter().map(f64::from).collect())
    })
    .collect()
}

/// The parameter at `path`.
pub fn get<'a>(params: &'a Params, path: &str) -> &'a [f64] {
  params.get(path).unwrap_or_else(|| panic!("no parameter {path}"))
}

/// The `Linear` at `prefix` applied to `rows` rows of `x`.
pub fn linear(params: &Params, count: &mut Counter, prefix: &str, x: &[f64], rows: usize) -> Vec<f64> {
  let weight = get(params, &format!("{prefix}.weight"));
  let bias = get(params, &format!("{prefix}.bias"));
  let inputs = x.len() / rows;

  affine(x, rows, &transpose(weight, inputs), Some(bias), count)
}

/// The `LayerNorm` at `prefix` applied to rows of `width`.
pub fn norm(params: &Params, count: &mut Counter, prefix: &str, x: &[f64], width: usize) -> Vec<f64> {
  let gamma = get(params, &format!("{prefix}.gamma"));
  let beta = get(params, &format!("{prefix}.beta"));

  layer_norm(x, width, gamma, beta, LN_EPSILON, count)
}

/// The attentive pool at `prefix` over the `valid` rows of `x`.
pub fn pool(params: &Params, count: &mut Counter, prefix: &str, x: &[f64], valid: &[bool]) -> Vec<f64> {
  let width = x.len() / valid.len();
  let score = get(params, &format!("{prefix}.score.weight"));
  let bias = get(params, &format!("{prefix}.score.bias"))[0];

  attentive_pool(x, [valid.len(), width], score, bias, valid, count)
}

/// The head at `prefix` over `rows` rows of `x`: `fc2(gelu(fc1(x)))`.
pub fn head(params: &Params, count: &mut Counter, prefix: &str, x: &[f64], rows: usize) -> Vec<f64> {
  let hidden = linear(params, count, &format!("{prefix}.fc1"), x, rows);
  let hidden = gelu(&hidden, count);

  linear(params, count, &format!("{prefix}.fc2"), &hidden, rows)
}

/// `[in, out]` row-major to `[out, in]`, or back.
pub fn transpose(weight: &[f64], inputs: usize) -> Vec<f64> {
  let outputs = weight.len() / inputs;

  (0..outputs * inputs)
    .map(|at| weight[(at % inputs) * outputs + at / inputs])
    .collect()
}

/// `a + b`, element by element.
pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
  a.iter().zip(b).map(|(x, y)| x + y).collect()
}
