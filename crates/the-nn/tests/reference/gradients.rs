//! Autodiff through the whole encoder against central differences of the oracle, in f64 on Flex: the gradient of
//! one scalar loss with respect to sampled inputs and sampled parameters of every stage.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use burn::optim::GradientsParams;
use burn::tensor::{DType, FloatDType, Tensor};
use the_compute::ops::sum_all;
use the_nn::dropout::Mode;
use the_nn::init::param_id;

use super::common::{
  Evaluate, Oracle, RATE_HZ, SEED, TEXT_DIM, basis, encoder, flags, ints, montage, read, relative, small, tensor,
  training, uniform,
};

/// Channels of the test montage.
const CHANNELS: usize = 6;

/// Tokens of the test tile.
const TOKENS: usize = 5;

/// Samples of each test window; every one fits in 5 tokens.
const LENGTHS: [usize; 3] = [17, 9, 20];

/// Word slots per reading.
const SLOTS: usize = 3;

/// The table rows each slot takes: two readings, every real row once, row 3 the zero row.
const PLACE: [i32; 6] = [2, 0, 3, 1, 3, 3];

/// The central-difference step.
const STEP: f64 = 1e-5;

/// One parameter entry whose gradient is checked: its path, rank and flat index.
const PARAMETERS: [(&str, usize, usize); 10] = [
  ("projection.log_gain", 1, 1),
  ("projection.mix", 2, 5),
  ("stem.conv.weight", 3, 17),
  ("stem.norm.gamma", 1, 3),
  ("temporal.blocks.0.q.weight", 2, 9),
  ("temporal.blocks.0.fc2.weight", 2, 30),
  ("word_pool.pool.score.weight", 2, 2),
  ("words.blocks.0.k.weight", 2, 11),
  ("sentence_pool.score.weight", 2, 3),
  ("head.fc2.weight", 2, 100),
];

/// The test inputs: fitted rows `[3, 4 n + 21, C]`, their validity, the windows' gains and the loss's weights.
struct Inputs {
  /// Fitted rows.
  x: Vec<f64>,
  /// Sample validity.
  valid: Vec<bool>,
  /// Each window's gain.
  gains: Vec<f64>,
  /// The weight of each output in the loss, `[2, d_e]`.
  upstream: Vec<f64>,
}

impl Inputs {
  /// The deterministic inputs.
  fn new() -> Self {
    let rows = 4 * TOKENS + 21;
    let raw = uniform(SEED, 41, LENGTHS.len() * rows * CHANNELS, 1.5);
    let valid: Vec<bool> = (0..LENGTHS.len() * rows)
      .map(|at| (10..10 + LENGTHS[at / rows]).contains(&(at % rows)))
      .collect();
    let x = raw
      .iter()
      .enumerate()
      .map(|(at, value)| if valid[at / CHANNELS] { *value } else { 0.0 })
      .collect();

    Self {
      x,
      valid,
      gains: vec![1.2, 0.8, 1.0],
      upstream: uniform(SEED, 42, 2 * TEXT_DIM, 1.0),
    }
  }

  /// The rows of one window.
  fn rows() -> usize {
    4 * TOKENS + 21
  }
}

/// The oracle's loss: `upstream . encoder(x)` with the parameters `oracle` holds.
fn oracle_loss(oracle: &mut Oracle, inputs: &Inputs, x: &[f64]) -> f64 {
  let config = small();
  let montage = montage(CHANNELS, config.degree);
  let filters = oracle.filters(&basis(&montage), CHANNELS);
  let rows = Inputs::rows();
  let width = config.words.width as usize;
  let mut table = Vec::new();

  for (at, gain) in inputs.gains.iter().enumerate() {
    table.extend(oracle.window(
      &x[at * rows * CHANNELS..(at + 1) * rows * CHANNELS],
      &inputs.valid[at * rows..(at + 1) * rows],
      *gain,
      &filters,
      CHANNELS,
      RATE_HZ,
    ));
  }

  table.extend(vec![0.0; width]);

  let mut out = Vec::new();

  for reading in PLACE.as_chunks::<SLOTS>().0 {
    let slots: Vec<f64> = reading
      .iter()
      .flat_map(|row| {
        let row = usize::try_from(*row).expect("a row");

        table[row * width..(row + 1) * width].to_vec()
      })
      .collect();
    let mask: Vec<bool> = reading.iter().map(|row| *row != 3).collect();

    out.extend(oracle.reading(&slots, &mask));
  }

  out.iter().zip(&inputs.upstream).map(|(y, g)| y * g).sum()
}

/// The central difference of `loss` in one coordinate, moved by `STEP` either way through `set`.
fn central(mut loss: impl FnMut(f64) -> f64, at: f64) -> f64 {
  (loss(at + STEP) - loss(at - STEP)) / (2.0 * STEP)
}

/// A parameter's gradient as f64, by rank.
fn parameter_gradient(gradients: &GradientsParams, path: &str, rank: usize) -> Vec<f64> {
  let id = param_id(path);
  let found = match rank {
    1 => gradients.get::<1>(id).map(read),
    2 => gradients.get::<2>(id).map(read),
    _ => gradients.get::<3>(id).map(read),
  };

  found.unwrap_or_else(|| panic!("no gradient for {path}"))
}

#[test]
fn autodiff_through_the_encoder_equals_central_differences_in_f64() {
  // The largest errors seen were 2.0e-7 (inputs) and 2.1e-8 (parameters) of the largest checked gradient. The
  // widest single gaps, about 5e-10 on entries near 2e-6, are the central difference's own: with a step of 1e-6
  // instead of 1e-5 they grow, as rounding in the loss takes over.
  let device = training();
  let config = small();
  let encoder = encoder(&config, CHANNELS, 31, &device);
  let inputs = Inputs::new();
  let rows = Inputs::rows();
  let windows = LENGTHS.len();
  let tiles = Evaluate::new(windows, &device);
  let readings = Evaluate::new(2, &device);

  let x = tensor(inputs.x.clone(), [windows, rows, CHANNELS], DType::F64, &device).require_grad();
  let words = encoder.windows(
    x.clone(),
    flags(inputs.valid.clone(), [windows, rows], &device),
    tensor(inputs.gains.clone(), [windows], DType::F64, &device),
    &encoder.filters(FloatDType::F64),
    &tiles.cx(Mode::Evaluate),
  );
  let mask: Vec<bool> = PLACE.iter().map(|row| *row != 3).collect();
  let out = encoder.sentences(
    encoder.table(vec![words]),
    &ints(PLACE.to_vec(), &device),
    &flags(mask, [2, SLOTS], &device),
    2,
    SLOTS,
    &readings.cx(Mode::Evaluate),
  );
  let upstream: Tensor<2> = tensor(inputs.upstream.clone(), [2, TEXT_DIM], DType::F64, &device);
  let gradients = sum_all(out * upstream).backward();
  let dx = read(x.grad(&gradients).expect("the input has a gradient"));
  let parameters = GradientsParams::from_grads(gradients, &encoder);

  // Inputs: ten valid samples spread over the three windows.
  let mut oracle = Oracle::new(&encoder, &config);
  let picks: Vec<usize> = (0..10)
    .map(|pick| {
      let window = pick % windows;
      let sample = 10 + (pick * 5) % LENGTHS[window];

      (window * rows + sample) * CHANNELS + pick % CHANNELS
    })
    .collect();
  let got: Vec<f64> = picks.iter().map(|at| dx[*at]).collect();
  let want: Vec<f64> = picks
    .iter()
    .map(|at| {
      let mut x = inputs.x.clone();

      central(
        |value| {
          x[*at] = value;
          oracle_loss(&mut oracle, &inputs, &x)
        },
        inputs.x[*at],
      )
    })
    .collect();
  let error = relative(&got, &want);
  println!("input gradients: relative error {error:e}");

  assert!(error < 1e-3, "input gradients: relative error {error}");

  // Parameters: one entry of every stage.
  let mut got = Vec::new();
  let mut want = Vec::new();

  for (path, rank, index) in PARAMETERS {
    got.push(parameter_gradient(&parameters, path, rank)[index]);

    let at = oracle.params[path][index];
    want.push(central(
      |value| {
        oracle.params.get_mut(path).expect("a parameter")[index] = value;
        oracle_loss(&mut oracle, &inputs, &inputs.x)
      },
      at,
    ));
    oracle.params.get_mut(path).expect("a parameter")[index] = at;
  }

  let error = relative(&got, &want);
  println!("parameter gradients: relative error {error:e}");

  for ((path, _, index), (got, want)) in PARAMETERS.iter().zip(got.iter().zip(&want)) {
    println!("  {path}[{index}]: autodiff {got:e}, central {want:e}");
  }

  assert!(error < 1e-3, "parameter gradients: relative error {error}");
  assert!(
    want.iter().all(|value| value.abs() > 0.0),
    "every checked gradient is non-zero"
  );
}
