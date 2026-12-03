//! The windowed tests' model and inputs: the small config, a model with every parameter drawn, a batch's inputs as
//! plain values and as a device batch, and the pass after the fit that an f64 test runs.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use burn::module::Param;
use burn::tensor::{DType, Device, Tensor};
use the_nn::batch::FitTables;
use the_nn::blocks::key_mask;
use the_nn::config::{HeadConfig, StackConfig, WindowedConfig};
use the_nn::dropout::{MaskSource, Mode};
use the_nn::harmonics::MontageBasis;
use the_nn::init::fill;
use the_nn::windowed::{WindowedBatch, WindowedEncoder};

use super::common::{SEED, flags, ints, real, rounded, scheme, tensor, uniform};
use super::windowed_oracle::{WindowedInputs, fit};

/// The small model's channels.
pub const CHANNELS: usize = 6;

/// The small model's window, in samples.
pub const WINDOW: usize = 21;

/// The small model's text width.
pub const TEXT: usize = 12;

/// A small windowed config: 6 channels, windows of 21 samples, every stage present.
pub fn tiny() -> WindowedConfig {
  WindowedConfig {
    channels: 6,
    window: 21,
    degree: 2,
    mixer_heads: 4,
    filters: 8,
    kernel: 5,
    conformer_heads: 4,
    conformer_layers: 2,
    words: StackConfig {
      width: 16,
      heads: 4,
      layers: 4,
      kernel: None,
      stride: None,
    },
    head: HeadConfig::Plain { hidden: 20 },
    dropout: 0.1,
    brain: None,
  }
}

/// The model `config` describes over `montage` into `text` on `device`, every parameter drawn non-trivially (biases,
/// norms and log-gains too), the harmonics those the model computed.
pub fn filled(
  config: &WindowedConfig,
  montage: &MontageBasis,
  text: usize,
  seed: u64,
  device: &Device,
) -> WindowedEncoder {
  let model = WindowedEncoder::new(config, montage, text, device).expect("the model builds");
  let id = model
    .frontend
    .as_ref()
    .expect("a windowed front end")
    .spatial_mixer
    .pos
    .harmonics
    .id;
  let basis = model.harmonics();
  let mut model = fill(model, seed, &scheme).expect("the model fills");

  model
    .frontend
    .as_mut()
    .expect("a windowed front end")
    .spatial_mixer
    .pos
    .harmonics = Param::initialized(id, basis).set_require_grad(false);

  model
}

/// `[N, C, T]` windows from `[N, T, C]` ones.
pub fn electrodes_first(windows: &[f64], channels: usize, samples: usize) -> Vec<f64> {
  let count = windows.len() / (channels * samples);
  let mut out = vec![0.0; windows.len()];

  for window in 0..count {
    for sample in 0..samples {
      for channel in 0..channels {
        out[(window * channels + channel) * samples + sample] =
          windows[(window * samples + sample) * channels + channel];
      }
    }
  }

  out
}

/// Inputs of `rows` readings of `words` slots: per slot, whether it holds a word, whether that word was fixated and
/// how many samples its window recorded (0 for none); the recorded samples are f32 values drawn from `stream`.
pub fn inputs(
  [rows, words, channels, window]: [usize; 4],
  slots: &[bool],
  fixated: &[bool],
  recorded: &[usize],
  stream: u64,
) -> WindowedInputs {
  let drawn = rounded(&uniform(SEED, stream, rows * words * window * channels, 2.0));
  let valid: Vec<bool> = (0..rows * words * window)
    .map(|at| at % window < recorded[at / window])
    .collect();
  let samples = drawn
    .iter()
    .enumerate()
    .map(|(at, value)| if valid[at / channels] { *value } else { 0.0 })
    .collect();

  WindowedInputs {
    samples,
    valid,
    class: (0..rows * words).map(|slot| slot % 2).collect(),
    slots: slots.to_vec(),
    fixated: fixated.to_vec(),
    rows,
    words,
    channels,
    window,
  }
}

/// `inputs` as a device batch, its samples in `dtype`.
pub fn batch(inputs: &WindowedInputs, dtype: DType, device: &Device) -> WindowedBatch {
  let WindowedInputs {
    rows,
    words,
    channels,
    window,
    ..
  } = *inputs;
  let windows = rows * words;
  let count = |n: usize| ints((0..i32::try_from(n).expect("few rows")).collect(), device);
  let class = inputs
    .class
    .iter()
    .map(|class| i32::try_from(*class).expect("few classes"))
    .collect();

  WindowedBatch {
    samples: tensor(inputs.samples.clone(), [windows, window, channels], dtype, device),
    valid: flags(inputs.valid.clone(), [windows, window], device),
    class: ints(class, device),
    window_keys: count(windows),
    slots: flags(inputs.slots.clone(), [rows, words], device),
    fixated: flags(inputs.fixated.clone(), [rows, words], device),
    keys: count(rows),
    rows,
    words,
    update: 4,
    seed: 9,
    masks: MaskSource::Device,
  }
}

// The fit's tables are f32, and it reads f32 samples only; so an f64 pass enters after it, here, with windows the
// oracle fitted, and runs every later stage as `WindowedEncoder::encode` chains them.
/// `[B, d_e]`: `model` over fitted windows `[B * L, C, T]` in their own dtype, with the slots of `batch`.
pub fn after_the_fit(model: &WindowedEncoder, windows: Tensor<3>, batch: &WindowedBatch, mode: Mode) -> Tensor<2> {
  let dtype = windows.dtype();
  let device = windows.device();
  let words = model
    .frontend
    .as_ref()
    .expect("a windowed front end")
    .forward(windows, &batch.windows_cx(mode));
  let [_, width] = words.dims();
  let x = words.reshape([batch.rows, batch.words, width]);
  let mask = key_mask(batch.word_mask());
  let positions: Vec<f64> = (0..batch.rows).flat_map(|_| (0..batch.words).map(real)).collect();
  let positions = tensor(positions, [batch.rows, batch.words], dtype, &device);
  let cx = batch.readings_cx(mode);
  let x = model
    .context_encoder
    .as_ref()
    .expect("a word stack")
    .forward(x, &positions, &mask, &cx);

  model
    .projection
    .forward(model.pool.as_ref().expect("a pool").forward(x, &mask), &cx)
}

/// `[B * L, C, T]`: the windows of `inputs` fitted by the oracle under `tables`, electrodes first.
pub fn fitted_windows(inputs: &WindowedInputs, tables: Option<&FitTables>) -> Vec<f64> {
  let WindowedInputs { channels, window, .. } = *inputs;
  let fitted: Vec<f64> = (0..inputs.rows * inputs.words)
    .flat_map(|slot| {
      fit(
        &inputs.samples[slot * window * channels..(slot + 1) * window * channels],
        &inputs.valid[slot * window..(slot + 1) * window],
        inputs.class[slot],
        channels,
        tables,
      )
    })
    .collect();

  electrodes_first(&fitted, channels, window)
}
