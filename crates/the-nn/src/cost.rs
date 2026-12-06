//! Parameter counts and multiply-adds, from a closed form per module.
//!
//! A multiply-add (MAC) is one multiply and one add of the forward pass, two FLOPs. The closed forms count every
//! matrix product, convolution and attention product; norms, activations, softmaxes and the weighting of a pool are
//! counted apart as element operations, one per value written, as the oracle's counter counts them. Bias additions,
//! the attention scale, the rotary turn, the fit and the projection's gains are counted by neither.

use std::ops::{Add, AddAssign};

use serde::Serialize;

use crate::config::{EncoderConfig, HeadConfig, StackConfig};

/// The errors of the `cost` module.
#[derive(Debug, thiserror::Error)]
pub enum CostError {}

/// What a module costs, in closed form.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Cost {
  /// Learned parameters.
  pub params: u64,
  /// Multiply-adds of the forward pass.
  pub macs: u64,
  /// Element operations of the forward pass: norms, activations, softmaxes and pool weightings.
  pub elementwise: u64,
}

impl Cost {
  /// The multiply-adds of one training step: three times the forward, by convention.
  #[must_use]
  pub const fn train(self) -> u64 {
    3 * self.macs
  }
}

impl Add for Cost {
  type Output = Self;

  fn add(self, other: Self) -> Self {
    Self {
      params: self.params + other.params,
      macs: self.macs + other.macs,
      elementwise: self.elementwise + other.elementwise,
    }
  }
}

impl AddAssign for Cost {
  fn add_assign(&mut self, other: Self) {
    *self = *self + other;
  }
}

/// The lengths of one batch, exact or as the ladder pads them: give the exact lengths for the work a batch needs,
/// the padded ones for the work a device does.
#[derive(Clone, Copy, Debug)]
pub struct CostShape<'a> {
  /// Channels of the frame, `C`.
  pub channels: u32,
  /// Samples of each window, `T`.
  pub window_samples: &'a [u32],
  /// Words of each reading, `L`.
  pub words_per_reading: &'a [u32],
}

/// Implemented by every config type.
pub trait ClosedForm {
  /// The learned parameters of the module the config builds.
  fn params(&self) -> u64;

  /// The forward cost of one batch of `shape`.
  fn forward(&self, shape: &CostShape<'_>) -> Cost;
}

/// The parameters of one pre-norm block of width `d` with feed-forward width `f`: `4 d^2 + 2 d f + f + 9 d` (`q`,
/// `k`, `v`, `o` with biases; two feed-forward maps; two norms).
#[must_use]
pub const fn params_block(d: u64, f: u64) -> u64 {
  4 * d * d + 2 * d * f + f + 9 * d
}

/// The linear multiply-adds of one block over `n` tokens: `n (4 d^2 + 2 d f)`.
#[must_use]
pub const fn macs_block_linear(n: u64, d: u64, f: u64) -> u64 {
  n * (4 * d * d + 2 * d * f)
}

/// The quadratic multiply-adds of one block over `n` tokens, the scores and their use: `2 n^2 d`.
#[must_use]
pub const fn macs_block_quadratic(n: u64, d: u64) -> u64 {
  2 * n * n * d
}

/// The multiply-adds of one block over `n` tokens: `n (4 d^2 + 2 d f) + 2 n^2 d`.
#[must_use]
pub const fn macs_block(n: u64, d: u64, f: u64) -> u64 {
  macs_block_linear(n, d, f) + macs_block_quadratic(n, d)
}

/// The element operations of one block over `n` tokens with `heads` heads: two norms `2 n d`, the softmax
/// `heads n^2` and the activation `n f`.
#[must_use]
pub const fn elementwise_block(n: u64, d: u64, f: u64, heads: u64) -> u64 {
  2 * n * d + heads * n * n + n * f
}

/// An encoder config with the width of the text encoder it maps into, which its head's size depends on.
#[derive(Clone, Copy, Debug)]
pub struct WithText<'a> {
  /// The encoder.
  pub config: &'a EncoderConfig,
  /// The text encoder's width, `d_e`.
  pub text_dim: u64,
}

impl EncoderConfig {
  /// This config with the text width `text_dim`, whose closed forms are the encoder's.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::config::EncoderConfig;
  /// use the_nn::cost::ClosedForm;
  ///
  /// assert_eq!(EncoderConfig::default().with_text(768).params(), 3_855_145);
  /// ```
  #[must_use]
  pub const fn with_text(&self, text_dim: u64) -> WithText<'_> {
    WithText { config: self, text_dim }
  }
}

/// The encoder's parameters, module by module.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct EncoderParams {
  /// `MontageProjection`: `(l + 1) + H K`.
  pub projection: u64,
  /// `Stem`: `K k d_t + 3 d_t`.
  pub stem: u64,
  /// The temporal stack: `N_t params_block(d_t, F_t) + 2 d_t`.
  pub temporal: u64,
  /// `WordPool`: `(d_t + 1) + (d_t d_w + d_w)`.
  pub word_pool: u64,
  /// The word stack: `N_w params_block(d_w, F_w) + 2 d_w`.
  pub words: u64,
  /// The sentence pool: `d_w + 1`.
  pub sentence_pool: u64,
  /// The head: `d_w p + p + p d_e + d_e`.
  pub head: u64,
}

impl EncoderParams {
  /// Every module's parameters together.
  #[must_use]
  pub const fn total(&self) -> u64 {
    self.projection + self.stem + self.temporal + self.word_pool + self.words + self.sentence_pool + self.head
  }
}

/// What one window costs, stage by stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct WindowCost {
  /// Tokens, `n = ceil(T / s)`.
  pub tokens: u64,
  /// The projection's multiply-adds, `C K T`.
  pub projection: u64,
  /// The stem's multiply-adds, `K k d_t n`.
  pub stem: u64,
  /// The temporal blocks' linear multiply-adds.
  pub linear: u64,
  /// The temporal blocks' attention multiply-adds.
  pub quadratic: u64,
  /// The word pool's multiply-adds, `n d_t + d_t d_w`.
  pub pool: u64,
  /// Element operations: the stem's activation and norm, the blocks, the final norm and the pool.
  pub elementwise: u64,
}

impl WindowCost {
  /// The window's multiply-adds.
  #[must_use]
  pub const fn macs(&self) -> u64 {
    self.projection + self.stem + self.linear + self.quadratic + self.pool
  }
}

/// What one reading costs, stage by stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ReadingCost {
  /// The word blocks' linear multiply-adds.
  pub linear: u64,
  /// The word blocks' attention multiply-adds.
  pub quadratic: u64,
  /// The sentence pool and the head, `L d_w + d_w p + p d_e`.
  pub pool_and_head: u64,
  /// Element operations: the blocks, the final norm, the pool and the head's activation.
  pub elementwise: u64,
}

impl ReadingCost {
  /// The reading's multiply-adds.
  #[must_use]
  pub const fn macs(&self) -> u64 {
    self.linear + self.quadratic + self.pool_and_head
  }
}

/// The sizes of one stack: width, feed-forward width, heads and layers.
const fn stack(config: &StackConfig) -> [u64; 4] {
  [
    config.width as u64,
    config.feed_forward() as u64,
    config.heads as u64,
    config.layers as u64,
  ]
}

impl WithText<'_> {
  /// The parameters, module by module.
  #[must_use]
  pub const fn params_by_module(&self) -> EncoderParams {
    let config = self.config;
    let [d_t, f_t, _, n_t] = stack(&config.temporal);
    let [d_w, f_w, _, n_w] = stack(&config.words);
    let harmonics = config.harmonics() as u64;
    let filters = config.filters as u64;
    let kernel = match config.temporal.kernel {
      Some(kernel) => kernel as u64,
      None => 0,
    };
    let HeadConfig::Plain { hidden } = config.head;
    let p = hidden as u64;

    EncoderParams {
      projection: (config.degree as u64 + 1) + harmonics * filters,
      stem: filters * kernel * d_t + 3 * d_t,
      temporal: n_t * params_block(d_t, f_t) + 2 * d_t,
      word_pool: (d_t + 1) + (d_t * d_w + d_w),
      words: n_w * params_block(d_w, f_w) + 2 * d_w,
      sentence_pool: d_w + 1,
      head: d_w * p + p + p * self.text_dim + self.text_dim,
    }
  }

  /// The multiply-adds of the step's filters `A = (Y diag(exp g)) P`, made once per step: `C H K`.
  #[must_use]
  pub const fn filters(&self, channels: u64) -> u64 {
    channels * self.config.harmonics() as u64 * self.config.filters as u64
  }

  /// What one window of `samples` samples over `channels` channels costs.
  #[must_use]
  pub const fn window(&self, channels: u64, samples: u64) -> WindowCost {
    let config = self.config;
    let [d_t, f_t, heads, n_t] = stack(&config.temporal);
    let [d_w, ..] = stack(&config.words);
    let filters = config.filters as u64;
    let (kernel, stride) = match (config.temporal.kernel, config.temporal.stride) {
      (Some(kernel), Some(stride)) => (kernel as u64, stride as u64),
      _ => (0, 1),
    };
    let n = samples.div_ceil(stride);

    WindowCost {
      tokens: n,
      projection: channels * filters * samples,
      stem: filters * kernel * d_t * n,
      linear: n_t * macs_block_linear(n, d_t, f_t),
      quadratic: n_t * macs_block_quadratic(n, d_t),
      pool: n * d_t + d_t * d_w,
      elementwise: 2 * n * d_t + n_t * elementwise_block(n, d_t, f_t, heads) + n * d_t + (n + n * d_t),
    }
  }

  /// What one reading of `words` words costs.
  #[must_use]
  pub const fn reading(&self, words: u64) -> ReadingCost {
    let config = self.config;
    let [d_w, f_w, heads, n_w] = stack(&config.words);
    let HeadConfig::Plain { hidden } = config.head;
    let p = hidden as u64;
    let l = words;

    ReadingCost {
      linear: n_w * macs_block_linear(l, d_w, f_w),
      quadratic: n_w * macs_block_quadratic(l, d_w),
      pool_and_head: l * d_w + d_w * p + p * self.text_dim,
      elementwise: n_w * elementwise_block(l, d_w, f_w, heads) + l * d_w + (l + l * d_w) + p,
    }
  }
}

impl ClosedForm for WithText<'_> {
  fn params(&self) -> u64 {
    self.params_by_module().total()
  }

  /// The step's filters once, `C H K`, then every window and every reading.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::config::EncoderConfig;
  /// use the_nn::cost::{ClosedForm, CostShape};
  ///
  /// let config = EncoderConfig::default();
  /// let cost = |window_samples: &[u32]| {
  ///   let shape = CostShape { channels: 105, window_samples, words_per_reading: &[] };
  ///
  ///   config.with_text(768).forward(&shape).macs
  /// };
  ///
  /// // One median window of 121 samples, beyond the step's filters.
  /// assert_eq!(cost(&[121]) - cost(&[]), 5_305_568);
  /// ```
  fn forward(&self, shape: &CostShape<'_>) -> Cost {
    let channels = u64::from(shape.channels);
    let mut cost = Cost {
      params: self.params(),
      macs: self.filters(channels),
      elementwise: 0,
    };

    for samples in shape.window_samples {
      let window = self.window(channels, u64::from(*samples));

      cost.macs += window.macs();
      cost.elementwise += window.elementwise;
    }

    for words in shape.words_per_reading {
      let reading = self.reading(u64::from(*words));

      cost.macs += reading.macs();
      cost.elementwise += reading.elementwise;
    }

    cost
  }
}
