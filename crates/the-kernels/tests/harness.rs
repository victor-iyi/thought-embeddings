//! The harness rejecting a deliberately wrong op, forward and gradient.

use std::f64::consts::PI;

use the_kernels::harness::{HarnessError, Op, Tolerance, check_forward, check_gradient};
use the_kernels::oracle::{Counter, gelu, linear, normal_cdf};
use the_store::counter::draw;

/// `len` values in `[-1, 1)`, a pure function of `seed`.
fn values(seed: u64, len: usize) -> Vec<f64> {
  (0..len as u64)
    .map(|index| unit_draw(seed, index) * 2.0 - 1.0)
    .collect()
}

/// A draw in `[0, 1)` from the top 53 bits.
#[expect(clippy::cast_precision_loss, reason = "53 bits convert to f64 exactly")]
fn unit_draw(seed: u64, index: u64) -> f64 {
  (draw(seed, 0, index) >> 11) as f64 / (1_u64 << 53) as f64
}

/// The standard normal density.
fn density(x: f64) -> f64 {
  (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// GELU with its true derivative, `Phi(x) + x phi(x)`.
struct ExactGelu;

impl Op for ExactGelu {
  fn forward(&self, x: &[f64]) -> Vec<f64> {
    x.iter().map(|v| v * normal_cdf(*v)).collect()
  }

  fn backward(&self, x: &[f64], upstream: &[f64]) -> Vec<f64> {
    x.iter()
      .zip(upstream)
      .map(|(v, g)| g * (normal_cdf(*v) + v * density(*v)))
      .collect()
  }
}

/// The tanh approximation of GELU: a wrong forward against the exact reference.
struct TanhGelu;

impl Op for TanhGelu {
  fn forward(&self, x: &[f64]) -> Vec<f64> {
    let c = (2.0 / PI).sqrt();

    x.iter()
      .map(|v| 0.5 * v * (1.0 + (c * (v + 0.044_715 * v * v * v)).tanh()))
      .collect()
  }

  fn backward(&self, x: &[f64], upstream: &[f64]) -> Vec<f64> {
    ExactGelu.backward(x, upstream)
  }
}

/// The exact GELU forward with a backward that forgets the `x phi(x)` term: a wrong gradient.
struct ForgetfulGelu;

impl Op for ForgetfulGelu {
  fn forward(&self, x: &[f64]) -> Vec<f64> {
    ExactGelu.forward(x)
  }

  fn backward(&self, x: &[f64], upstream: &[f64]) -> Vec<f64> {
    x.iter().zip(upstream).map(|(v, g)| g * normal_cdf(*v)).collect()
  }
}

/// `y = x W^T` for a square `W`, with a backward that is right (`g W`) or wrong (`g W^T`).
struct Map {
  /// The weight, `[3, 3]`.
  weight: Vec<f64>,
  /// Whether the backward transposes by mistake.
  transposed: bool,
}

impl Op for Map {
  fn forward(&self, x: &[f64]) -> Vec<f64> {
    linear(x, 1, &self.weight, None, &mut Counter::default())
  }

  fn backward(&self, _x: &[f64], upstream: &[f64]) -> Vec<f64> {
    (0..3)
      .map(|i| {
        (0..3)
          .map(|o| {
            upstream[o]
              * if self.transposed {
                self.weight[i * 3 + o]
              } else {
                self.weight[o * 3 + i]
              }
          })
          .sum()
      })
      .collect()
  }
}

/// Inputs across both tails and the middle.
const INPUTS: [f64; 7] = [-4.0, -1.5, -0.3, 0.0, 0.2, 1.0, 3.5];

/// The forward bound for an op that should equal the oracle to rounding.
const FORWARD: Tolerance = Tolerance {
  relative: 1e-12,
  absolute: 1e-15,
};

// Central differences at h = 1e-5: truncation of order h^2 f''' (about 1e-10) plus rounding of order eps / h
// (about 1e-11). The exact op's measured largest error is 1.9e-11 absolute and 4.2e-9 relative (the test prints
// it); a wrong gradient here misses by a whole term, 0.24 for the forgotten x phi(x) at x = 1.
const GRADIENT: Tolerance = Tolerance {
  relative: 1e-7,
  absolute: 1e-8,
};

#[test]
fn the_harness_passes_an_op_that_matches_the_oracle_forward_and_gradient() {
  let upstream = values(7, INPUTS.len());
  let forward =
    check_forward(&ExactGelu, |x| gelu(x, &mut Counter::default()), &INPUTS, FORWARD).unwrap_or_else(|e| panic!("{e}"));
  let gradient = check_gradient(&ExactGelu, &INPUTS, &upstream, 1e-5, GRADIENT).unwrap_or_else(|e| panic!("{e}"));

  println!("exact GELU: forward {forward:?}, gradient {gradient:?}");

  assert_eq!((forward.compared, gradient.compared), (INPUTS.len(), INPUTS.len()));

  let map = Map {
    weight: values(8, 9),
    transposed: false,
  };

  check_gradient(&map, &values(9, 3), &values(10, 3), 1e-5, GRADIENT).unwrap_or_else(|e| panic!("{e}"));
}

#[test]
fn the_harness_rejects_a_wrong_forward() {
  let result = check_forward(&TanhGelu, |x| gelu(x, &mut Counter::default()), &INPUTS, FORWARD);

  assert!(
    matches!(result, Err(HarnessError::Mismatch { what: "forward", .. })),
    "{result:?}"
  );
}

#[test]
fn the_harness_rejects_a_wrong_gradient() {
  let upstream = values(7, INPUTS.len());
  let result = check_gradient(&ForgetfulGelu, &INPUTS, &upstream, 1e-5, GRADIENT);

  assert!(
    matches!(result, Err(HarnessError::Mismatch { what: "gradient", .. })),
    "{result:?}"
  );

  let map = Map {
    weight: values(8, 9),
    transposed: true,
  };
  let result = check_gradient(&map, &values(9, 3), &values(10, 3), 1e-5, GRADIENT);

  assert!(
    matches!(result, Err(HarnessError::Mismatch { what: "gradient", .. })),
    "{result:?}"
  );
}

#[test]
fn the_harness_rejects_an_output_of_the_wrong_length() {
  let result = check_forward(&ExactGelu, |x| x[1..].to_vec(), &INPUTS, FORWARD);

  assert_eq!(
    result,
    Err(HarnessError::Length {
      what: "forward",
      expected: INPUTS.len() - 1,
      actual: INPUTS.len()
    })
  );
}
