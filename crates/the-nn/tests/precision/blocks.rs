//! Each block against the oracle: the rotary block, the stack and the attentive pool, in f32 and in f64 on Flex,
//! with a window whose keys are all masked among them.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::collections::HashMap;

use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData};
use the_kernels::oracle::{Counter, attention, attentive_pool, gelu, layer_norm, linear, rotary};
use the_nn::blocks::{AttentivePool, RotaryBlock, RotaryStack, key_mask};
use the_nn::config::StackConfig;
use the_nn::dropout::{DropCx, Group, MaskSource, Mode};
use the_nn::init::fill;
use the_nn::precision::LN_EPSILON;

use super::common::{add, params, read, relative, uniform};
use super::{SEED, scheme};

/// Model width of the test blocks.
const WIDTH: usize = 16;

/// Heads of the test blocks: 4 of width 4.
const HEADS: usize = 4;

/// Tokens per window of the short case.
const TOKENS: usize = 9;

// The default policy's longest window, 770 samples, is 193 tokens at stride 4.
/// Tokens per window of the long case.
const LONG: usize = 193;

/// Windows: all keys valid; the last three padding; every key padding.
const WINDOWS: usize = 3;

/// The oracle's view of a test's parameters, with Burn's `[in, out]` maps transposed to `[out, in]`.
struct Oracle {
  /// Parameters by path.
  params: HashMap<String, Vec<f64>>,
}

impl Oracle {
  /// The parameter at `path`.
  fn get(&self, path: &str) -> &[f64] {
    self.params.get(path).unwrap_or_else(|| panic!("no parameter {path}"))
  }

  /// The `Linear` at `prefix` applied to `rows` rows of `x`.
  fn linear(&self, prefix: &str, x: &[f64], rows: usize) -> Vec<f64> {
    let weight = self.get(&format!("{prefix}.weight"));
    let inputs = x.len() / rows;
    let outputs = weight.len() / inputs;
    let transposed: Vec<f64> = (0..outputs * inputs)
      .map(|at| weight[(at % inputs) * outputs + at / inputs])
      .collect();

    linear(
      x,
      rows,
      &transposed,
      Some(self.get(&format!("{prefix}.bias"))),
      &mut Counter::default(),
    )
  }

  /// The `LayerNorm` at `prefix` applied to rows of `width`.
  fn norm(&self, prefix: &str, x: &[f64], width: usize) -> Vec<f64> {
    layer_norm(
      x,
      width,
      self.get(&format!("{prefix}.gamma")),
      self.get(&format!("{prefix}.beta")),
      LN_EPSILON,
      &mut Counter::default(),
    )
  }

  /// The rotary block at `prefix` on one window `[n, d]`.
  fn block(&self, prefix: &str, x: &[f64], positions: &[f64], valid: &[bool]) -> Vec<f64> {
    let n = positions.len();
    let shape = [n, HEADS, WIDTH / HEADS];
    let normed = self.norm(&join(prefix, "norm1"), x, WIDTH);
    let queries = rotary(&self.linear(&join(prefix, "q"), &normed, n), shape, positions);
    let keys = rotary(&self.linear(&join(prefix, "k"), &normed, n), shape, positions);
    let values = self.linear(&join(prefix, "v"), &normed, n);
    let attended = attention(&queries, &keys, &values, shape, valid, &mut Counter::default());
    let x = add(x, &self.linear(&join(prefix, "o"), &attended, n));
    let hidden = gelu(
      &self.linear(&join(prefix, "fc1"), &self.norm(&join(prefix, "norm2"), &x, WIDTH), n),
      &mut Counter::default(),
    );

    add(&x, &self.linear(&join(prefix, "fc2"), &hidden, n))
  }
}

/// `prefix.name`, or `name` alone at the root.
fn join(prefix: &str, name: &str) -> String {
  if prefix.is_empty() {
    name.to_owned()
  } else {
    format!("{prefix}.{name}")
  }
}

/// The test windows: inputs `[W, n, d]`, positions `[W, n]` on the token scale (the second window at 1 kHz, so half
/// steps), and key validity `[W, n]`.
fn windows(tokens: usize) -> (Vec<f64>, Vec<f64>, Vec<bool>) {
  let x = uniform(SEED, 31, WINDOWS * tokens * WIDTH, 2.0);
  let positions: Vec<f64> = (0..WINDOWS * tokens)
    .map(|at| {
      let (window, token) = (at / tokens, f64::from(u16::try_from(at % tokens).expect("few tokens")));

      match window {
        0 => token,
        1 => 3.0 + 0.5 * token,
        _ => 40.0 + token,
      }
    })
    .collect();
  let valid = (0..WINDOWS * tokens)
    .map(|at| match at / tokens {
      0 => true,
      1 => at % tokens < tokens - 3,
      _ => false,
    })
    .collect();

  (x, positions, valid)
}

/// The tensors of the test windows in `dtype`: inputs, positions and the additive key mask.
fn tensors(dtype: DType, tokens: usize, device: &Device) -> (Tensor<3>, Tensor<2>, Tensor<4>) {
  let (x, positions, valid) = windows(tokens);
  let options = (device, dtype);

  (
    Tensor::from_data(TensorData::new(x, [WINDOWS, tokens, WIDTH]), options),
    Tensor::from_data(TensorData::new(positions, [WINDOWS, tokens]), options),
    key_mask(Tensor::<2, Bool>::from_data(
      TensorData::new(valid, [WINDOWS, tokens]),
      device,
    )),
  )
}

/// The oracle on every window, with `per_window(x, positions, valid)`.
fn oracle_windows(tokens: usize, per_window: impl Fn(&[f64], &[f64], &[bool]) -> Vec<f64>) -> Vec<f64> {
  let (x, positions, valid) = windows(tokens);

  (0..WINDOWS)
    .flat_map(|window| {
      per_window(
        &x[window * tokens * WIDTH..(window + 1) * tokens * WIDTH],
        &positions[window * tokens..(window + 1) * tokens],
        &valid[window * tokens..(window + 1) * tokens],
      )
    })
    .collect()
}

/// Runs `check` with an evaluation context on Flex.
fn evaluate<T>(check: impl FnOnce(&DropCx<'_>, &Device) -> T) -> T {
  let device = Device::flex();
  let keys = Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32, 1, 2], [WINDOWS]), &device);
  let source = MaskSource::Device;
  let cx = DropCx {
    mode: Mode::Evaluate,
    seed: 1,
    update: 0,
    keys: &keys,
    source: &source,
    group: Group::Tile(0),
  };

  check(&cx, &device)
}

/// The largest error of the block against the oracle in `dtype`.
fn block_error(dtype: DType, tokens: usize) -> f64 {
  evaluate(|cx, device| {
    let block = RotaryBlock::new(WIDTH, HEADS, 4 * WIDTH, 0.1, 0, device).expect("a valid block");
    let block = fill(block, 17, &scheme).expect("the block fills");
    let oracle = Oracle { params: params(&block) };
    let (x, positions, mask) = tensors(dtype, tokens, device);

    let got = read(block.forward(x, &positions, &mask, cx));
    let want = oracle_windows(tokens, |x, positions, valid| oracle.block("", x, positions, valid));

    relative(&got, &want)
  })
}

#[test]
fn the_rotary_block_equals_the_oracle_in_f32() {
  // f32 rounding through two norms, six maps, the angles and a softmax: the largest errors seen were 9.1e-8 of the
  // largest value at 9 tokens and 1.6e-7 at 193.
  for tokens in [TOKENS, LONG] {
    let error = block_error(DType::F32, tokens);

    assert!(error < 1e-5, "{tokens} tokens: relative error {error}");
  }
}

#[test]
fn the_rotary_block_equals_the_oracle_in_f64() {
  // The largest errors seen were 1.7e-16 at 9 tokens and 3.0e-16 at 193.
  for tokens in [TOKENS, LONG] {
    let error = block_error(DType::F64, tokens);

    assert!(error < 1e-12, "{tokens} tokens: relative error {error}");
  }
}

/// The largest error of a two-block stack against the oracle in `dtype`.
fn stack_error(dtype: DType) -> f64 {
  evaluate(|cx, device| {
    let config = StackConfig {
      width: 16,
      heads: 4,
      layers: 2,
      kernel: None,
      stride: None,
    };
    let stack = RotaryStack::new(&config, 0.1, 0, device).expect("a valid stack");
    let stack = fill(stack, 23, &scheme).expect("the stack fills");
    let oracle = Oracle { params: params(&stack) };
    let (x, positions, mask) = tensors(dtype, TOKENS, device);

    let got = read(stack.forward(x, &positions, &mask, cx));
    let want = oracle_windows(TOKENS, |x, positions, valid| {
      let x = oracle.block("blocks.0", x, positions, valid);
      let x = oracle.block("blocks.1", &x, positions, valid);

      oracle.norm("norm", &x, WIDTH)
    });

    relative(&got, &want)
  })
}

#[test]
fn the_rotary_stack_equals_the_oracle_in_f32() {
  let error = stack_error(DType::F32);

  // As the block, twice, then a norm: the largest error seen was 1.2e-7 of the largest value.
  assert!(error < 1e-5, "relative error {error}");
}

#[test]
fn the_rotary_stack_equals_the_oracle_in_f64() {
  // The largest error seen was 3.1e-16.
  let error = stack_error(DType::F64);

  assert!(error < 1e-12, "relative error {error}");
}

/// The largest error of the pool against the oracle in `dtype`, and the pooled window whose rows are all masked.
fn pool_error(dtype: DType) -> (f64, Vec<f64>) {
  evaluate(|_, device| {
    let pool = fill(AttentivePool::new(WIDTH, device), 29, &scheme).expect("the pool fills");
    let oracle = Oracle { params: params(&pool) };
    let (x, _, mask) = tensors(dtype, TOKENS, device);

    let got = read(pool.forward(x, &mask));
    let want = oracle_windows(TOKENS, |x, _, valid| {
      attentive_pool(
        x,
        [TOKENS, WIDTH],
        oracle.get("score.weight"),
        oracle.get("score.bias")[0],
        valid,
        &mut Counter::default(),
      )
    });

    (relative(&got, &want), got[2 * WIDTH..].to_vec())
  })
}

#[test]
fn the_attentive_pool_equals_the_oracle_and_pools_a_fully_masked_window_to_zeros() {
  let (error, masked) = pool_error(DType::F32);

  // One f32 softmax and a weighted sum of nine rows: the largest error seen was 1.1e-7 of the largest value (3.9e-16
  // in f64).
  assert!(error < 1e-5, "relative error {error}");
  assert_eq!(masked, vec![0.0; WIDTH]);

  let (error, masked) = pool_error(DType::F64);
  assert!(error < 1e-12, "relative error {error}");
  assert_eq!(masked, vec![0.0; WIDTH]);
}

#[test]
fn a_training_pass_drops_and_stays_finite() {
  let device = Device::flex();
  let block = RotaryBlock::new(WIDTH, HEADS, 4 * WIDTH, 0.5, 0, &device).expect("a valid block");
  let block = fill(block, 17, &scheme).expect("the block fills");
  let (x, positions, mask) = tensors(DType::F32, TOKENS, &device);
  let keys = Tensor::<1, Int>::from_data(TensorData::new(vec![0_i32, 1, 2], [WINDOWS]), &device);
  let source = MaskSource::Device;
  let cx = |mode| DropCx {
    mode,
    seed: 1,
    update: 0,
    keys: &keys,
    source: &source,
    group: Group::Tile(0),
  };

  let trained = read(block.forward(x.clone(), &positions, &mask, &cx(Mode::Train)));
  let evaluated = read(block.forward(x, &positions, &mask, &cx(Mode::Evaluate)));

  assert!(trained.iter().all(|value| value.is_finite()));
  assert_ne!(trained, evaluated);
}
