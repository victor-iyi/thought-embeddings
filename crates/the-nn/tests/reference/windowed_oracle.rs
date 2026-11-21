//! The f64 oracle of the windowed model, from its definition: parameters read by path, then only
//! `the_kernels::oracle` and plain loops. It never runs a module of the model, and it computes the harmonics from the
//! electrodes' positions instead of reading the model's constant.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use the_kernels::oracle::{Counter, attention, conv1d, fit_zscore, gelu, real_harmonics, rotary};
use the_nn::batch::{FitScale, FitTables};
use the_nn::config::WindowedConfig;
use the_nn::windowed::WindowedEncoder;

use super::common::params::{linear, norm, pool};
use super::common::{Params, add, get, head, params, real, rounded, transpose};

/// The inputs of one batch in the windowed layout, as plain values.
#[derive(Clone, Debug)]
pub struct WindowedInputs {
  /// `[B * L, T, C]` raw samples (f32 values), zero where there is no sample.
  pub samples: Vec<f64>,
  /// `[B * L, T]`: which samples are recorded ones.
  pub valid: Vec<bool>,
  /// `[B * L]`: each window's row of the fit tables.
  pub class: Vec<usize>,
  /// `[B, L]`: the slots that hold a word of the sentence.
  pub slots: Vec<bool>,
  /// `[B, L]`: the slots whose word was fixated.
  pub fixated: Vec<bool>,
  /// Readings, `B`.
  pub rows: usize,
  /// Word slots per reading, `L`.
  pub words: usize,
  /// Electrodes, `C`.
  pub channels: usize,
  /// Samples per window, `T`.
  pub window: usize,
}

/// The windowed model in f64: its parameters by path, its config, the counter every operation adds to, and the
/// electrodes' harmonics `Y` computed from their positions.
pub struct WindowedOracle {
  /// Parameters by path, Burn's `[in, out]` maps as stored.
  pub params: Params,
  /// The config the model was built from.
  pub config: WindowedConfig,
  /// The counter every operation adds to.
  pub count: Counter,
  /// `[C, (degree + 1)^2]`: the harmonics at the config's degree, rounded once to f32 as the model's constant is.
  pub harmonics: Vec<f64>,
}

impl WindowedOracle {
  /// The oracle of `model`, built from `config` over electrodes at `xyz`.
  pub fn new(model: &WindowedEncoder, config: &WindowedConfig, xyz: &[[f64; 3]]) -> Self {
    Self {
      params: params(model),
      config: config.clone(),
      count: Counter::default(),
      harmonics: rounded(&real_harmonics(xyz, config.degree as usize)),
    }
  }

  /// `[C, T]`: `proj(Y * exp(log_scale)[degree of each column])`.
  pub fn code(&mut self) -> Vec<f64> {
    let side = self.config.degree as usize + 1;
    let width = side * side;
    let channels = self.harmonics.len() / width;
    let gains = get(&self.params, "frontend.spatial_mixer.pos.log_scale");

    // Column `l^2 + l + m` is of degree `l`, so the degree of a column is the root of the column, rounded down.
    let scaled: Vec<f64> = self
      .harmonics
      .iter()
      .enumerate()
      .map(|(at, value)| {
        let column = at % width;
        let degree = (0..side)
          .find(|degree| (degree + 1) * (degree + 1) > column)
          .expect("a degree");

        value * gains[degree].exp()
      })
      .collect();

    self.linear("frontend.spatial_mixer.pos.proj", &scaled, channels)
  }

  /// `[n, d]`: [`attend`] over the model's parameters.
  pub fn attention(
    &mut self,
    prefix: &str,
    x: &[f64],
    heads: usize,
    positions: Option<&[f64]>,
    valid: &[bool],
  ) -> Vec<f64> {
    attend(&self.params, &mut self.count, prefix, x, heads, positions, valid)
  }

  /// `[C, T]`: the spatial mixer over one window `[C, T]`, given the electrodes' `code` `[C, T]`.
  pub fn mixer(&mut self, window: &[f64], code: &[f64]) -> Vec<f64> {
    let samples = self.config.window as usize;
    let channels = window.len() / samples;
    let heads = largest_divisor(samples, self.config.mixer_heads as usize);
    let x = add(window, code);
    let normed = self.norm("frontend.spatial_mixer.norm", &x, samples);
    let attended = self.attention(
      "frontend.spatial_mixer.attn.",
      &normed,
      heads,
      None,
      &vec![true; channels],
    );

    add(&x, &attended)
  }

  /// `[S, F]`: the post-norm conformer layer at `prefix` over `x` `[S, F]`.
  pub fn conformer_layer(&mut self, prefix: &str, x: &[f64]) -> Vec<f64> {
    let filters = self.config.filters as usize;
    let steps = x.len() / filters;
    let heads = largest_divisor(filters, self.config.conformer_heads as usize);
    let attended = self.attention(&format!("{prefix}.self_attn."), x, heads, None, &vec![true; steps]);
    let x = self.norm(&format!("{prefix}.norm1"), &add(x, &attended), filters);
    let hidden = self.linear(&format!("{prefix}.linear1"), &x, steps);
    let hidden = gelu(&hidden, &mut self.count);
    let out = self.linear(&format!("{prefix}.linear2"), &hidden, steps);

    self.norm(&format!("{prefix}.norm2"), &add(&x, &out), filters)
  }

  /// `[d_w]`: one window's word vector from the window `[C, T]` the frontend reads (fitted, electrodes first).
  pub fn conformer(&mut self, window: &[f64], code: &[f64]) -> Vec<f64> {
    let samples = self.config.window as usize;
    let channels = window.len() / samples;
    let filters = self.config.filters as usize;
    let kernel = self.config.kernel as usize;
    let pad = kernel / 2;
    let mixed = self.mixer(window, code);

    // `[C, T]` -> `[T + 2 pad, C]`, with `pad` zero samples on each side.
    let mut padded = vec![0.0; (samples + 2 * pad) * channels];
    for channel in 0..channels {
      for sample in 0..samples {
        padded[(pad + sample) * channels + channel] = mixed[channel * samples + sample];
      }
    }

    let rows = samples + 2 * pad;
    let temporal = conv1d(
      &padded,
      [1, rows, channels],
      get(&self.params, "frontend.temporal.weight"),
      get(&self.params, "frontend.temporal.bias"),
      1,
      &mut self.count,
    );
    let h = gelu(&temporal, &mut self.count);
    let steps = h.len() / filters;
    let spatial = conv1d(
      &h,
      [1, steps, filters],
      get(&self.params, "frontend.spatial.weight"),
      get(&self.params, "frontend.spatial.bias"),
      1,
      &mut self.count,
    );
    let h = gelu(&spatial, &mut self.count);
    let mut h = self.norm("frontend.norm", &h, filters);

    for layer in 0..self.config.conformer_layers {
      h = self.conformer_layer(&format!("frontend.transformer.layers.{layer}"), &h);
    }

    let mean: Vec<f64> = (0..filters)
      .map(|filter| (0..steps).map(|step| h[step * filters + filter]).sum::<f64>() / real(steps))
      .collect();

    self.linear("frontend.head", &mean, 1)
  }

  /// `[L, d]`: the pre-norm rotary word layer at `prefix` over `x` `[L, d]`, at `positions`, keys masked by `valid`.
  pub fn word_layer(&mut self, prefix: &str, x: &[f64], positions: &[f64], valid: &[bool]) -> Vec<f64> {
    let width = self.config.words.width as usize;
    let slots = valid.len();
    let heads = self.config.words.heads as usize;
    let normed = self.norm(&format!("{prefix}.norm1"), x, width);
    let attended = self.attention(&format!("{prefix}.attn."), &normed, heads, Some(positions), valid);
    let x = add(x, &attended);
    let normed = self.norm(&format!("{prefix}.norm2"), &x, width);
    let hidden = self.linear(&format!("{prefix}.mlp.fc1"), &normed, slots);
    let hidden = gelu(&hidden, &mut self.count);

    add(&x, &self.linear(&format!("{prefix}.mlp.fc2"), &hidden, slots))
  }

  /// `[L, d]`: the word layers over one reading's slots `x` `[L, d]`, then the final norm.
  pub fn words(&mut self, x: &[f64], positions: &[f64], valid: &[bool]) -> Vec<f64> {
    let width = self.config.words.width as usize;
    let mut x = x.to_vec();

    for layer in 0..self.config.words.layers {
      x = self.word_layer(&format!("context_encoder.layers.{layer}"), &x, positions, valid);
    }

    self.norm("context_encoder.norm", &x, width)
  }

  /// `[d]`: the attentive pool over the `valid` slots of `x` `[L, d]`.
  pub fn pool(&mut self, x: &[f64], valid: &[bool]) -> Vec<f64> {
    pool(&self.params, &mut self.count, "pool", x, valid)
  }

  /// `[rows, d_e]`: the head over `rows` rows of `x`.
  pub fn head(&mut self, x: &[f64], rows: usize) -> Vec<f64> {
    head(&self.params, &mut self.count, "projection", x, rows)
  }

  /// `[B, d_e]`: the sentence vectors of `inputs`, fitted by `tables` (the identity when `None`).
  pub fn encode(&mut self, inputs: &WindowedInputs, tables: Option<&FitTables>) -> Vec<f64> {
    let WindowedInputs {
      channels,
      window,
      rows,
      words,
      ..
    } = *inputs;
    let width = self.config.words.width as usize;
    let code = self.code();
    let mut vectors = Vec::with_capacity(rows * words * width);

    for slot in 0..rows * words {
      let samples = &inputs.samples[slot * window * channels..(slot + 1) * window * channels];
      let valid = &inputs.valid[slot * window..(slot + 1) * window];
      let fitted = fit(samples, valid, inputs.class[slot], channels, tables);

      vectors.extend(self.conformer(&transpose(&fitted, window), &code));
    }

    let mask = word_mask(&inputs.slots, &inputs.fixated, words);
    let positions: Vec<f64> = (0..words).map(real).collect();
    let mut pooled = Vec::with_capacity(rows * width);

    for reading in 0..rows {
      let x = &vectors[reading * words * width..(reading + 1) * words * width];
      let valid = &mask[reading * words..(reading + 1) * words];
      let x = self.words(x, &positions, valid);

      pooled.extend(self.pool(&x, valid));
    }

    self.head(&pooled, rows)
  }

  /// The `Linear` at `prefix` applied to `rows` rows of `x`.
  fn linear(&mut self, prefix: &str, x: &[f64], rows: usize) -> Vec<f64> {
    linear(&self.params, &mut self.count, prefix, x, rows)
  }

  /// The `LayerNorm` at `prefix` applied to rows of `width`.
  fn norm(&mut self, prefix: &str, x: &[f64], width: usize) -> Vec<f64> {
    norm(&self.params, &mut self.count, prefix, x, width)
  }
}

/// `[n, d]`: the windowed attention whose maps sit at `{prefix}q`, `{prefix}k`, `{prefix}v` and `{prefix}out` (so
/// `prefix` ends with a dot, or is empty for an attention on its own), of `heads` heads over the rows of `x`
/// `[n, d]`, turned at `positions` when given, its keys masked by `valid`.
pub fn attend(
  params: &Params,
  count: &mut Counter,
  prefix: &str,
  x: &[f64],
  heads: usize,
  positions: Option<&[f64]>,
  valid: &[bool],
) -> Vec<f64> {
  let n = valid.len();
  let shape = [n, heads, x.len() / n / heads];
  let turn = |x: Vec<f64>| match positions {
    Some(positions) => rotary(&x, shape, positions),
    None => x,
  };
  let queries = turn(linear(params, count, &format!("{prefix}q"), x, n));
  let keys = turn(linear(params, count, &format!("{prefix}k"), x, n));
  let values = linear(params, count, &format!("{prefix}v"), x, n);
  let attended = attention_all_masked_uniform(&queries, &keys, &values, shape, valid, count);

  linear(params, count, &format!("{prefix}out"), &attended, n)
}

/// `[T, C]`: one window `[T, C]` fitted by row `class` of `tables` (the identity when `None`), its unrecorded samples
/// zero.
pub fn fit(samples: &[f64], valid: &[bool], class: usize, channels: usize, tables: Option<&FitTables>) -> Vec<f64> {
  let Some(tables) = tables else {
    return fit_zscore(
      samples,
      channels,
      &vec![0.0; channels],
      &vec![1.0; channels],
      &vec![true; channels],
      valid,
    );
  };
  let row = class * channels..(class + 1) * channels;
  let FitScale::Diagonal(scale) = &tables.scale else {
    panic!("the test fits are z-scores");
  };
  let shift: Vec<f64> = tables.shift[row.clone()].iter().map(|v| f64::from(*v)).collect();
  let scale: Vec<f64> = scale[row.clone()].iter().map(|v| f64::from(*v)).collect();
  let good: Vec<bool> = tables.good[row].iter().map(|flag| *flag != 0).collect();

  fit_zscore(samples, channels, &shift, &scale, &good, valid)
}

/// `[B, L]`: the slots that count, by the rule: a slot counts when it holds a word of the sentence and was fixated;
/// in a sentence with no fixated word, every word of the sentence counts.
pub fn word_mask(slots: &[bool], fixated: &[bool], words: usize) -> Vec<bool> {
  let mut mask = vec![false; slots.len()];

  for reading in 0..slots.len() / words {
    let range = reading * words..(reading + 1) * words;
    let mut any = false;

    for slot in range.clone() {
      any |= slots[slot] && fixated[slot];
    }

    for slot in range {
      mask[slot] = if any { slots[slot] && fixated[slot] } else { slots[slot] };
    }
  }

  mask
}

// A masked key adds -1e30 to its score, which absorbs any score of a practical size: a query whose keys are all
// masked therefore has equal scores, and the softmax weighs every key equally. Zero queries give exactly those equal
// scores over every key, through the same kernel and with the same count.
/// `[n, heads, dim]`: [`attention`], except that when no key is valid every key gets weight `1 / n`.
pub fn attention_all_masked_uniform(
  q: &[f64],
  k: &[f64],
  v: &[f64],
  shape: [usize; 3],
  valid: &[bool],
  count: &mut Counter,
) -> Vec<f64> {
  if valid.iter().any(|flag| *flag) {
    attention(q, k, v, shape, valid, count)
  } else {
    attention(&vec![0.0; q.len()], k, v, shape, &vec![true; valid.len()], count)
  }
}

/// The largest divisor of `value` that is at most `target`, and at least 1: the heads an attention runs.
pub fn largest_divisor(value: usize, target: usize) -> usize {
  let mut heads = target.min(value).max(1);

  while !value.is_multiple_of(heads) {
    heads -= 1;
  }

  heads
}
