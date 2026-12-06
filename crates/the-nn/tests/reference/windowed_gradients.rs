//! Autodiff through the whole windowed model against central differences of its oracle, in f64 on Flex: the gradient
//! of one scalar loss with respect to sampled window samples and one sampled entry of a parameter of every stage; and
//! the constant harmonics take no gradient.

use burn::optim::GradientsParams;
use burn::tensor::{DType, Tensor};
use the_compute::ops::sum_all;
use the_nn::dropout::Mode;
use the_nn::init::param_id;

use super::common::{SEED, montage, read, relative, tensor, training, uniform};
use super::windowed_inputs::{CHANNELS, TEXT, WINDOW, after_the_fit, batch, filled, fitted_windows, inputs, tiny};
use super::windowed_oracle::{WindowedInputs, WindowedOracle};

/// The central-difference step.
const STEP: f64 = 1e-5;

/// Readings and word slots of the test batch.
const ROWS: usize = 2;
const SLOTS: usize = 3;

/// One parameter entry whose gradient is checked, one per stage: its path, rank and flat index.
const PARAMETERS: [(&str, usize, usize); 10] = [
  ("frontend.spatial_mixer.pos.log_scale", 1, 1),
  ("frontend.spatial_mixer.pos.proj.weight", 2, 40),
  ("frontend.spatial_mixer.attn.q.weight", 2, 100),
  ("frontend.temporal.weight", 3, 37),
  ("frontend.spatial.weight", 3, 9),
  ("frontend.transformer.layers.0.linear1.weight", 2, 50),
  ("frontend.head.weight", 2, 21),
  ("context_encoder.layers.0.attn.k.weight", 2, 77),
  ("pool.score.weight", 2, 5),
  ("projection.fc2.weight", 2, 33),
];

/// The test batch: reading 0 has three words, the second not fixated; reading 1 two fixated words, the second
/// recorded for 15 samples, and a slot past its end.
fn test_inputs() -> WindowedInputs {
  let slots = [true, true, true, true, true, false];
  let fixated = [true, false, true, true, true, false];
  let recorded = [WINDOW, 0, WINDOW, WINDOW, 15, 0];
  let mut inputs = inputs([ROWS, SLOTS, CHANNELS, WINDOW], &slots, &fixated, &recorded, 61);

  // One fit class: the identity fit has one row.
  inputs.class.fill(0);

  inputs
}

/// The oracle's loss: `upstream . model(samples)` with the parameters `oracle` holds.
fn oracle_loss(oracle: &mut WindowedOracle, inputs: &WindowedInputs, samples: &[f64], upstream: &[f64]) -> f64 {
  let inputs = WindowedInputs {
    samples: samples.to_vec(),
    ..inputs.clone()
  };

  oracle
    .encode(&inputs, None)
    .iter()
    .zip(upstream)
    .map(|(y, g)| y * g)
    .sum()
}

/// The central difference of `loss` in one coordinate at `at`.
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
fn the_windowed_models_gradients_equal_central_differences_of_the_oracle() {
  // The largest errors seen were 7.0e-7 (inputs) and 3.8e-8 (parameters) of the largest checked gradient.
  let device = training();
  let config = tiny();
  let montage = montage(CHANNELS, config.degree);
  let model = filled(&config, &montage, TEXT, 41, &device);
  let inputs = test_inputs();
  let upstream = uniform(SEED, 62, ROWS * TEXT, 1.0);

  let harmonics = &model
    .frontend
    .as_ref()
    .expect("a windowed front end")
    .spatial_mixer
    .pos
    .harmonics;

  let harmonics_id = harmonics.id;

  assert!(!harmonics.is_require_grad(), "the harmonics are a constant");

  // The windows enter after the fit, which reads f32 samples only; with the identity fit they are the samples.
  let windows = tensor(
    fitted_windows(&inputs, None),
    [ROWS * SLOTS, CHANNELS, WINDOW],
    DType::F64,
    &device,
  )
  .require_grad();
  let out = after_the_fit(
    &model,
    windows.clone(),
    &batch(&inputs, DType::F32, &device),
    Mode::Evaluate,
  );
  let weights: Tensor<2> = tensor(upstream.clone(), [ROWS, TEXT], DType::F64, &device);
  let gradients = sum_all(out * weights).backward();
  let dx = read(windows.grad(&gradients).expect("the windows have a gradient"));
  let parameters = GradientsParams::from_grads(gradients, &model);

  assert!(
    parameters.get::<2>(harmonics_id).is_none(),
    "no gradient reaches the harmonics"
  );

  // Inputs: ten recorded samples spread over the fixated windows.
  let mut oracle = WindowedOracle::new(&model, &config, &montage.xyz);
  let fixated = [0, 2, 3, 4];
  let picks: Vec<usize> = (0..10)
    .map(|pick| {
      let slot = fixated[pick % fixated.len()];
      let sample = (pick * 7) % if slot == 4 { 15 } else { WINDOW };

      (slot * WINDOW + sample) * CHANNELS + pick % CHANNELS
    })
    .collect();
  // A sample `[slot, sample, channel]` sits at `[slot, channel, sample]` of the windows.
  let got: Vec<f64> = picks
    .iter()
    .map(|at| {
      let (slot, sample, channel) = (at / (WINDOW * CHANNELS), at / CHANNELS % WINDOW, at % CHANNELS);

      dx[(slot * CHANNELS + channel) * WINDOW + sample]
    })
    .collect();
  let want: Vec<f64> = picks
    .iter()
    .map(|at| {
      let mut samples = inputs.samples.clone();

      central(
        |value| {
          samples[*at] = value;
          oracle_loss(&mut oracle, &inputs, &samples, &upstream)
        },
        inputs.samples[*at],
      )
    })
    .collect();
  let error = relative(&got, &want);
  println!("windowed input gradients: relative error {error:e}");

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
        oracle_loss(&mut oracle, &inputs, &inputs.samples, &upstream)
      },
      at,
    ));
    oracle.params.get_mut(path).expect("a parameter")[index] = at;
  }

  let error = relative(&got, &want);
  println!("windowed parameter gradients: relative error {error:e}");

  for ((path, _, index), (got, want)) in PARAMETERS.iter().zip(got.iter().zip(&want)) {
    println!("  {path}[{index}]: autodiff {got:e}, central {want:e}");
  }

  assert!(error < 1e-3, "parameter gradients: relative error {error}");
  assert!(
    want.iter().all(|value| value.abs() > 0.0),
    "every checked gradient is non-zero"
  );
}
