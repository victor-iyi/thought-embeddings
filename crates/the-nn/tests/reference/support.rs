//! What the encoder tests share: deterministic inputs, a montage, the f64 oracle encoder assembled from
//! `the_kernels::oracle`, and the tiles and fits a device pass reads.

#![allow(
  dead_code,
  reason = "compiled into several test binaries; each uses a different part"
)]

use std::collections::HashMap;
use std::sync::OnceLock;

use burn::module::Module;
use burn::store::{ModuleSnapshot, bridge};
use burn::tensor::{Bool, DType, Device, Int, Tensor, TensorData};
use the_compute::counter::draw;
use the_compute::{Compute, Settings};
use the_kernels::oracle::{Counter, attention, attentive_pool, conv1d, fit_zscore, gelu, layer_norm, linear, rotary};
use the_nn::batch::{FitOp, FitScale, FitTables, Tile};
use the_nn::config::{EncoderConfig, HeadConfig, StackConfig};
use the_nn::dropout::{DropCx, Group, MaskSource, Mode};
use the_nn::encoder::{Encoder, POSITIONS_PER_SECOND};
use the_nn::harmonics::MontageBasis;
use the_nn::init::{Scheme, fill};
use the_nn::precision::LN_EPSILON;

/// The default policy's window lengths in samples: median, 99th percentile and longest.
pub const ZUCO_WINDOWS: [usize; 3] = [121, 318, 770];

/// The default policy's words per reading: median, 99th percentile and most.
pub const ZUCO_READINGS: [usize; 3] = [11, 28, 37];

/// The text width of the test encoders: E5's.
pub const TEXT_DIM: usize = 768;

/// The sample rate of the test frames, in Hz.
pub const RATE_HZ: f64 = 500.0;

/// The seed of the encoder tests' inputs, the first argument of [`uniform`].
pub const SEED: u64 = 37;

/// `n` values in `[-scale, scale)`, a pure function of `seed` and `stream`.
pub fn uniform(seed: u64, stream: u64, n: usize, scale: f64) -> Vec<f64> {
  (0..n as u64)
    .map(|index| {
      #[expect(clippy::cast_precision_loss, reason = "53 bits convert to f64 exactly")]
      let unit = (draw(seed, stream, index) >> 11) as f64 / 9_007_199_254_740_992.0;

      (2.0 * unit - 1.0) * scale
    })
    .collect()
}

/// `values` rounded once to f32, then widened back: what an f32 tensor holds.
pub fn rounded(values: &[f64]) -> Vec<f64> {
  #[expect(
    clippy::cast_possible_truncation,
    reason = "inputs are rounded to f32 once, on purpose"
  )]
  let rounded = values.iter().map(|value| f64::from(*value as f32)).collect();

  rounded
}

/// Maps drawn by fan-in, every other parameter (biases, norms, log-gains) uniform in (-0.5, 0.5), so none is trivial.
pub fn scheme(path: &str) -> Scheme {
  match path.rsplit('.').next() {
    Some("weight" | "mix") => Scheme::FanIn,
    _ => Scheme::Uniform { bound: 0.5 },
  }
}

/// `n` channel names.
pub fn names(n: usize) -> Vec<String> {
  (0..n).map(|channel| format!("E{channel}")).collect()
}

/// `n` positions on the upper part of a sphere of radius 9 (a Fibonacci spiral): a stand-in for a montage.
pub fn positions(n: usize) -> Vec<[f64; 3]> {
  let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());

  (0..n)
    .map(|channel| {
      let at = f64::from(u32::try_from(channel).expect("few channels"));
      let total = f64::from(u32::try_from(n).expect("few channels"));
      let z = 1.0 - 1.1 * (at + 0.5) / total;
      let r = (1.0 - z * z).sqrt();
      let angle = golden * at;

      [9.0 * r * angle.cos(), 9.0 * r * angle.sin(), 9.0 * z]
    })
    .collect()
}

/// The montage basis of `n` channels at degree `degree`.
pub fn montage(n: usize, degree: u32) -> MontageBasis {
  MontageBasis::from_positions(&names(n), &positions(n), degree).expect("a valid montage")
}

/// The float parameters of `module` by path, as f64.
pub fn params<M: Module>(module: &M) -> HashMap<String, Vec<f64>> {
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

/// Reads a tensor back as f64, whatever its float dtype.
pub fn read<const D: usize>(x: Tensor<D>) -> Vec<f64> {
  if x.dtype() == DType::F64 {
    x.into_data().try_to_vec().expect("f64 data")
  } else {
    let values: Vec<f32> = x.into_data().try_to_vec().expect("f32 data");

    values.into_iter().map(f64::from).collect()
  }
}

/// The largest absolute difference over the largest absolute reference value.
pub fn relative(got: &[f64], want: &[f64]) -> f64 {
  assert_eq!(got.len(), want.len(), "lengths");

  let peak = want.iter().fold(0.0_f64, |peak, value| peak.max(value.abs()));
  let error = got
    .iter()
    .zip(want)
    .fold(0.0_f64, |error, (a, b)| error.max((a - b).abs()));

  error / peak
}

/// A float tensor of `values` in `dtype` on `device`.
pub fn tensor<const D: usize>(values: Vec<f64>, shape: [usize; D], dtype: DType, device: &Device) -> Tensor<D> {
  Tensor::from_data(TensorData::new(values, shape), (device, dtype))
}

/// A bool tensor of `values` on `device`.
pub fn flags<const D: usize>(values: Vec<bool>, shape: [usize; D], device: &Device) -> Tensor<D, Bool> {
  Tensor::from_data(TensorData::new(values, shape), device)
}

/// An int tensor of `values` on `device`.
pub fn ints(values: Vec<i32>, device: &Device) -> Tensor<1, Int> {
  let len = values.len();

  Tensor::from_data(TensorData::new(values, [len]), device)
}

/// The one Flex compute of a test binary, its tuning folder a temporary one kept for the process.
///
/// Every device of the binary comes from here (through [`device`] or [`training`]): the runtime's settings are fixed
/// by the first tensor or autodiff graph, so a device made by hand can win the race and make this call fail.
pub fn compute() -> &'static Compute {
  static COMPUTE: OnceLock<(tempfile::TempDir, Compute)> = OnceLock::new();

  &COMPUTE
    .get_or_init(|| {
      let tuning = tempfile::tempdir().expect("a temporary folder");
      let compute = Compute::resolve(Some("flex"), &Settings::in_dir(tuning.path())).expect("Flex resolves");

      (tuning, compute)
    })
    .1
}

/// The Flex device for inference, taken from [`compute`] so that nothing touches Burn before the runtime is set up.
pub fn device() -> Device {
  compute().device().clone()
}

/// The same device with autodiff, taken from [`compute`] for the same reason.
pub fn training() -> Device {
  compute().training()
}

/// An evaluation context over `rows` rows.
pub struct Evaluate {
  /// The rows' ids.
  pub keys: Tensor<1, Int>,
  /// No host masks.
  pub source: MaskSource,
}

impl Evaluate {
  /// A context of `rows` rows on `device`.
  pub fn new(rows: usize, device: &Device) -> Self {
    Self {
      keys: ints((0..i32::try_from(rows).expect("few rows")).collect(), device),
      source: MaskSource::Device,
    }
  }

  /// The context, in `mode`.
  pub fn cx(&self, mode: Mode) -> DropCx<'_> {
    DropCx {
      mode,
      seed: 3,
      update: 5,
      keys: &self.keys,
      source: &self.source,
      group: Group::Tile(0),
    }
  }
}

/// A filled encoder of `config` over `channels` channels on `device`.
pub fn encoder(config: &EncoderConfig, channels: usize, seed: u64, device: &Device) -> Encoder {
  let encoder =
    Encoder::new(config, &montage(channels, config.degree), RATE_HZ, TEXT_DIM, device).expect("a valid encoder");

  fill(encoder, seed, &scheme).expect("the encoder fills")
}

/// A small encoder config: every stage present, widths a test can afford in many central differences.
pub fn small() -> EncoderConfig {
  let stack = |stack: StackConfig| StackConfig {
    width: 8,
    heads: 2,
    layers: 1,
    ..stack
  };

  EncoderConfig {
    degree: 2,
    filters: 4,
    temporal: stack(StackConfig::temporal()),
    words: stack(StackConfig::words()),
    head: HeadConfig::Plain { hidden: 6 },
    ..EncoderConfig::default()
  }
}

/// One window of a tile: its real samples and its fit class.
#[derive(Clone, Debug)]
pub struct Window {
  /// `[T, C]` raw samples (before the fit), f32 values.
  pub samples: Vec<f64>,
  /// Its class: the row of the fit tables.
  pub class: usize,
}

impl Window {
  /// A window of `len` samples over `channels` channels from `stream`, in class `class`.
  pub fn new(len: usize, channels: usize, stream: u64, class: usize) -> Self {
    Self {
      samples: rounded(&uniform(SEED, stream, len * channels, 3.0)),
      class,
    }
  }

  /// Samples in the window.
  pub fn len(&self, channels: usize) -> usize {
    self.samples.len() / channels
  }
}

/// A fit of `classes` classes over `channels` channels, each class its own group and recording, with some bad
/// channels.
pub fn tables(channels: usize, classes: usize) -> FitTables {
  let narrow = |values: Vec<f64>| -> Vec<f32> {
    #[expect(clippy::cast_possible_truncation, reason = "fit tables are f32")]
    let narrowed = values.into_iter().map(|value| value as f32).collect();

    narrowed
  };
  let good = (0..classes * channels)
    .map(|at| u8::from(!(at % channels).is_multiple_of(7) || at % channels == 0))
    .collect();

  FitTables {
    shift: narrow(uniform(SEED, 71, classes * channels, 0.5)),
    scale: FitScale::Diagonal(narrow(
      uniform(SEED, 72, classes * channels, 1.0)
        .iter()
        .map(|v| 1.0 + 0.5 * v)
        .collect(),
    )),
    good,
    class_group: (0..u32::try_from(classes).expect("few classes")).collect(),
    class_recording: (0..u32::try_from(classes).expect("few classes")).collect(),
    channels,
  }
}

/// The oracle's fitted samples of `window` `[T, C]` under `tables`, and the window's gain `C / good`.
pub fn fitted(window: &Window, tables: &FitTables) -> (Vec<f64>, f64) {
  let channels = tables.channels;
  let row = window.class * channels..(window.class + 1) * channels;
  let shift: Vec<f64> = tables.shift[row.clone()].iter().map(|v| f64::from(*v)).collect();
  let FitScale::Diagonal(scale) = &tables.scale else {
    panic!("the test fits are z-scores");
  };
  let scale: Vec<f64> = scale[row.clone()].iter().map(|v| f64::from(*v)).collect();
  let good: Vec<bool> = tables.good[row].iter().map(|flag| *flag != 0).collect();
  let len = window.len(channels);
  let samples = fit_zscore(&window.samples, channels, &shift, &scale, &good, &vec![true; len]);
  let count = good.iter().filter(|flag| **flag).count();

  (samples, real(channels) / real(count))
}

/// A tile of `windows` at `tokens` tokens, each window's samples after the stem's 10 rows of padding; `None` is a
/// padding window. Returns the tile and, per window, its rows `[4 n + 21, C]` and validity (raw, before the fit).
pub fn tile(windows: &[Option<&Window>], tokens: usize, channels: usize, device: &Device) -> Tile {
  let rows = Tile::samples_for(tokens);
  let count = windows.len();
  let mut samples = vec![0.0; count * rows * channels];
  let mut valid = vec![false; count * rows];
  let mut class = Vec::with_capacity(count);

  for (at, window) in windows.iter().enumerate() {
    let Some(window) = window else {
      class.push(0);
      continue;
    };
    let len = window.len(channels);

    assert!(
      len <= 4 * tokens,
      "a window of {len} samples in a tile of {tokens} tokens"
    );

    let start = (at * rows + 10) * channels;
    samples[start..start + len * channels].copy_from_slice(&window.samples);
    valid[at * rows + 10..at * rows + 10 + len].fill(true);
    class.push(i32::try_from(window.class).expect("few classes"));
  }

  Tile {
    samples: tensor(samples, [count, rows, channels], DType::F32, device),
    valid: flags(valid, [count, rows], device),
    class: ints(class, device),
    keys: ints((0..i32::try_from(count).expect("few windows")).collect(), device),
    tokens,
    windows: count,
  }
}

/// The fit on the device, for `tables`.
pub fn fit_op(tables: &FitTables) -> FitOp {
  FitOp::new(tables, compute()).expect("valid tables")
}

/// A count as an f64.
pub fn real(count: usize) -> f64 {
  f64::from(u32::try_from(count).expect("a small count"))
}

/// The oracle encoder: the module's parameters by path, run through `the_kernels::oracle` in f64.
pub struct Oracle {
  /// Parameters by path, Burn's `[in, out]` maps as stored.
  pub params: HashMap<String, Vec<f64>>,
  /// The config the encoder was built from.
  pub config: EncoderConfig,
  /// The counter every operation adds to.
  pub count: Counter,
}

impl Oracle {
  /// The oracle of `encoder`, built from `config`.
  pub fn new(encoder: &Encoder, config: &EncoderConfig) -> Self {
    Self {
      params: params(encoder),
      config: config.clone(),
      count: Counter::default(),
    }
  }

  /// The parameter at `path`.
  pub fn get(&self, path: &str) -> &[f64] {
    self.params.get(path).unwrap_or_else(|| panic!("no parameter {path}"))
  }

  /// The `Linear` at `prefix` applied to `rows` rows of `x`.
  pub fn linear(&mut self, prefix: &str, x: &[f64], rows: usize) -> Vec<f64> {
    let weight = self.get(&format!("{prefix}.weight")).to_vec();
    let bias = self.get(&format!("{prefix}.bias")).to_vec();
    let inputs = x.len() / rows;

    linear(x, rows, &transpose(&weight, inputs), Some(&bias), &mut self.count)
  }

  /// The `LayerNorm` at `prefix` applied to rows of `width`.
  pub fn norm(&mut self, prefix: &str, x: &[f64], width: usize) -> Vec<f64> {
    let gamma = self.get(&format!("{prefix}.gamma")).to_vec();
    let beta = self.get(&format!("{prefix}.beta")).to_vec();

    layer_norm(x, width, &gamma, &beta, LN_EPSILON, &mut self.count)
  }

  /// The rotary block at `prefix` of `heads` heads on one sequence `[n, d]`.
  pub fn block(&mut self, prefix: &str, x: &[f64], heads: usize, positions: &[f64], valid: &[bool]) -> Vec<f64> {
    let n = positions.len();
    let width = x.len() / n;
    let shape = [n, heads, width / heads];
    let normed = self.norm(&format!("{prefix}.norm1"), x, width);
    let queries = rotary(&self.linear(&format!("{prefix}.q"), &normed, n), shape, positions);
    let keys = rotary(&self.linear(&format!("{prefix}.k"), &normed, n), shape, positions);
    let values = self.linear(&format!("{prefix}.v"), &normed, n);
    let attended = attention(&queries, &keys, &values, shape, valid, &mut self.count);
    let x = add(x, &self.linear(&format!("{prefix}.o"), &attended, n));
    let normed = self.norm(&format!("{prefix}.norm2"), &x, width);
    let hidden = self.linear(&format!("{prefix}.fc1"), &normed, n);
    let hidden = gelu(&hidden, &mut self.count);

    add(&x, &self.linear(&format!("{prefix}.fc2"), &hidden, n))
  }

  /// The stack at `prefix` of `layers` blocks of `heads` heads, then its norm.
  pub fn stack(
    &mut self,
    prefix: &str,
    x: &[f64],
    [heads, layers]: [usize; 2],
    positions: &[f64],
    valid: &[bool],
  ) -> Vec<f64> {
    let width = x.len() / positions.len();
    let mut x = x.to_vec();

    for layer in 0..layers {
      x = self.block(&format!("{prefix}.blocks.{layer}"), &x, heads, positions, valid);
    }

    self.norm(&format!("{prefix}.norm"), &x, width)
  }

  /// The attentive pool at `prefix` over `valid` rows of `x`.
  pub fn pool(&mut self, prefix: &str, x: &[f64], valid: &[bool]) -> Vec<f64> {
    let width = x.len() / valid.len();
    let score = self.get(&format!("{prefix}.score.weight")).to_vec();
    let bias = self.get(&format!("{prefix}.score.bias"))[0];

    attentive_pool(x, [valid.len(), width], &score, bias, valid, &mut self.count)
  }

  /// `A [C, K]`: the filters of the f32 basis `basis` `[C, H]`, `(Y diag(exp g)) P`.
  pub fn filters(&mut self, basis: &[f64], channels: usize) -> Vec<f64> {
    let gains = self.get("projection.log_gain").to_vec();
    let mix = self.get("projection.mix").to_vec();
    let harmonics = basis.len() / channels;
    let scaled: Vec<f64> = basis
      .iter()
      .enumerate()
      .map(|(at, value)| {
        let column = at % harmonics;
        let degree = (0..gains.len())
          .find(|degree| (degree + 1) * (degree + 1) > column)
          .expect("a degree");

        value * gains[degree].exp()
      })
      .collect();

    linear(&scaled, channels, &transpose(&mix, harmonics), None, &mut self.count)
  }

  /// `[T, K]`: fitted samples `[T, C]` through `filters` `[C, K]`, times `gain`.
  pub fn project(&mut self, x: &[f64], filters: &[f64], channels: usize, gain: f64) -> Vec<f64> {
    let rows = x.len() / channels;

    linear(x, rows, &transpose(filters, channels), None, &mut self.count)
      .into_iter()
      .map(|value| value * gain)
      .collect()
  }

  /// `[n, d_t]`: the stem over projected rows `[T, K]`, with the convolution's own kernel and stride.
  pub fn stem(&mut self, x: &[f64]) -> Vec<f64> {
    let width = self.config.temporal.width as usize;
    let filters = self.config.filters as usize;
    let stride = self.config.temporal.stride.expect("a stride") as usize;
    let weight = self.get("stem.conv.weight").to_vec();
    let bias = self.get("stem.conv.bias").to_vec();
    let rows = x.len() / filters;
    let tokens = conv1d(x, [1, rows, filters], &weight, &bias, stride, &mut self.count);
    let tokens = gelu(&tokens, &mut self.count);

    self.norm("stem.norm", &tokens, width)
  }

  /// `[d_w]`: one window's word vector from its fitted rows `[4 n + 21, C]` (padding included) and their validity.
  pub fn window(
    &mut self,
    x: &[f64],
    valid: &[bool],
    gain: f64,
    filters: &[f64],
    channels: usize,
    rate_hz: f64,
  ) -> Vec<f64> {
    let config = self.config.clone();
    let stride = config.temporal.stride.expect("a stride") as usize;
    let kernel = config.temporal.kernel.expect("a kernel") as usize;
    let lead = (kernel - stride) / 2;
    let projected = self.project(x, filters, channels, gain);
    let tokens = self.stem(&projected);
    let n = tokens.len() / config.temporal.width as usize;
    let token_valid: Vec<bool> = (0..n)
      .map(|token| {
        valid[lead + token * stride..lead + (token + 1) * stride]
          .iter()
          .any(|flag| *flag)
      })
      .collect();
    let positions: Vec<f64> = (0..n)
      .map(|token| real(token) * real(stride) * POSITIONS_PER_SECOND / rate_hz)
      .collect();
    let shape = [config.temporal.heads as usize, config.temporal.layers as usize];
    let tokens = self.stack("temporal", &tokens, shape, &positions, &token_valid);
    let pooled = self.pool("word_pool.pool", &tokens, &token_valid);

    self.linear("word_pool.map", &pooled, 1)
  }

  /// `[d_e]`: one reading's sentence vector from its word slots `[L, d_w]` and which slots hold a word.
  pub fn reading(&mut self, x: &[f64], valid: &[bool]) -> Vec<f64> {
    let config = self.config.clone();
    let positions: Vec<f64> = (0..valid.len()).map(real).collect();
    let shape = [config.words.heads as usize, config.words.layers as usize];
    let words = self.stack("words", x, shape, &positions, valid);
    let pooled = self.pool("sentence_pool", &words, valid);
    let hidden = self.linear("head.fc1", &pooled, 1);
    let hidden = gelu(&hidden, &mut self.count);

    self.linear("head.fc2", &hidden, 1)
  }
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

/// The f32 basis of `montage`, widened: what the device's constant holds.
pub fn basis(montage: &MontageBasis) -> Vec<f64> {
  rounded(&montage.y)
}

/// A tile's windows (`None` for padding) as the oracle fits them: rows `[W, 4 n + 21, C]` with the stem's 10 rows
/// of padding before each window, their validity `[W, 4 n + 21]`, and each window's gain (1 for padding).
pub fn fitted_tile(windows: &[Option<&Window>], tokens: usize, tables: &FitTables) -> (Vec<f64>, Vec<bool>, Vec<f64>) {
  let channels = tables.channels;
  let rows = Tile::samples_for(tokens);
  let mut x = vec![0.0; windows.len() * rows * channels];
  let mut valid = vec![false; windows.len() * rows];
  let mut gains = vec![1.0; windows.len()];

  for (at, window) in windows.iter().enumerate() {
    if let Some(window) = window {
      let (samples, gain) = fitted(window, tables);
      let len = window.len(channels);
      let start = at * rows + 10;

      x[start * channels..(start + len) * channels].copy_from_slice(&samples);
      valid[start..start + len].fill(true);
      gains[at] = gain;
    }
  }

  (x, valid, gains)
}

/// The oracle's word vectors `[W, d_w]` of fitted rows, validity and gains as [`fitted_tile`] gives them, over
/// `montage` at `rate_hz`.
pub fn oracle_windows(
  oracle: &mut Oracle,
  (x, valid, gains): &(Vec<f64>, Vec<bool>, Vec<f64>),
  montage: &MontageBasis,
  rate_hz: f64,
) -> Vec<f64> {
  let channels = montage.len();
  let rows = valid.len() / gains.len();
  let filters = oracle.filters(&basis(montage), channels);
  let mut words = Vec::new();

  for (at, gain) in gains.iter().enumerate() {
    words.extend(oracle.window(
      &x[at * rows * channels..(at + 1) * rows * channels],
      &valid[at * rows..(at + 1) * rows],
      *gain,
      &filters,
      channels,
      rate_hz,
    ));
  }

  words
}
