//! The windowed model's parameters and multiply-adds in closed form, in the conventions of [`crate::cost`].
//!
//! The parameters are held to the built modules, and the multiply-adds to worked rows counted layer by layer.

use serde::Serialize;

use crate::config::{BrainConfig, HeadConfig, WindowedConfig};
use crate::cost::{ClosedForm, Cost, CostShape, elementwise_block, macs_block, params_block};

use super::largest_divisor;

/// The windowed model's config with the width of the text encoder it maps into, which its head's size depends on.
#[derive(Clone, Copy, Debug)]
pub struct WindowedWithText<'a> {
  /// The model.
  pub config: &'a WindowedConfig,
  /// The text encoder's width, `d_e`.
  pub text_dim: u64,
}

impl WindowedConfig {
  /// This config with the text width `text_dim`, whose closed forms are the model's.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::config::WindowedConfig;
  /// use the_nn::cost::ClosedForm;
  ///
  /// assert_eq!(WindowedConfig::default().with_text(768).params(), 4_351_680);
  /// ```
  #[must_use]
  pub const fn with_text(&self, text_dim: u64) -> WindowedWithText<'_> {
    WindowedWithText { config: self, text_dim }
  }
}

/// The model's learned parameters, part by part; the constant harmonics are not among them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct WindowedParams {
  /// The spatial mixer: `(l + 1) + (H T + T) + 2 T + (4 T^2 + 4 T)`.
  pub mixer: u64,
  /// The raw conformer without its mixer: `(C F k + F) + (F^2 + F) + 2 F + N_c params_block(F, 4 F) + (F d_w + d_w)`.
  pub conformer: u64,
  /// The brain front end in place of the mixer and the conformer ([`BrainConfig`]):
  /// `2 K^2 D1 + (D1^2 + D1) + (S + 1) D1^2 + blocks + (2 D2^2 + 2 D2) + (2 D2 + 1) + (2 D2 d_w + d_w)`, each block
  /// `(3 D2 D_in + D2) + (3 D2^2 + D2) + (6 D2^2 + 2 D2) + 4 D2`.
  pub brain: u64,
  /// The word stack: `N_w params_block(d_w, 4 d_w) + 2 d_w`.
  pub words: u64,
  /// The attentive pool: `d_w + 1`.
  pub pool: u64,
  /// The head: `d_w p + p + p d_e + d_e`.
  pub head: u64,
}

impl WindowedParams {
  /// Every part's parameters together.
  #[must_use]
  pub const fn total(&self) -> u64 {
    self.mixer + self.conformer + self.brain + self.words + self.pool + self.head
  }
}

impl WindowedWithText<'_> {
  /// The sizes every closed form reads: `[C, T, H, F, k, N_c, d_w, N_w, p]`.
  const fn sizes(&self) -> [u64; 9] {
    let config = self.config;
    let side = config.degree as u64 + 1;
    let HeadConfig::Plain { hidden } = config.head;

    [
      config.channels as u64,
      config.window as u64,
      side * side,
      config.filters as u64,
      config.kernel as u64,
      config.conformer_layers as u64,
      config.words.width as u64,
      config.words.layers as u64,
      hidden as u64,
    ]
  }

  /// The learned parameters, part by part.
  #[must_use]
  #[expect(
    clippy::many_single_char_names,
    reason = "the sizes keep the names the closed forms give them"
  )]
  pub const fn params_by_part(&self) -> WindowedParams {
    let [c, t, h, f, k, n_c, d_w, n_w, p] = self.sizes();
    let head = d_w * p + p + p * self.text_dim + self.text_dim;
    let words = n_w * params_block(d_w, 4 * d_w) + 2 * d_w;

    match &self.config.brain {
      Some(brain) => WindowedParams {
        mixer: 0,
        conformer: 0,
        brain: brain_params(brain, d_w),
        words: if brain.context { words } else { 0 },
        pool: 0,
        head,
      },
      None => WindowedParams {
        mixer: (self.config.degree as u64 + 1) + (h * t + t) + 2 * t + (4 * t * t + 4 * t),
        conformer: (c * f * k + f) + (f * f + f) + 2 * f + n_c * params_block(f, 4 * f) + (f * d_w + d_w),
        brain: 0,
        words,
        pool: d_w + 1,
        head,
      },
    }
  }

  /// The samples the conformer's layers run over: `T + 2 (k / 2) - k + 1`, which is `T` for an odd kernel.
  #[must_use]
  pub const fn steps(&self) -> u64 {
    let [_, t, _, _, k, ..] = self.sizes();

    t + 2 * (k / 2) + 1 - k
  }

  /// The multiply-adds and element operations of one window over `channels` channels, whatever its recorded length:
  /// the model reads every window at its fixed length.
  #[must_use]
  #[expect(
    clippy::many_single_char_names,
    reason = "the sizes keep the names the closed forms give them"
  )]
  pub fn window(&self, channels: u64) -> Cost {
    let [_, t, _, f, k, n_c, d_w, ..] = self.sizes();

    if let Some(brain) = &self.config.brain {
      return brain_window(brain, channels, t, d_w);
    }

    let c = channels;
    let s = self.steps();
    let config = self.config;
    let mixer_heads = largest_divisor(config.window as usize, config.mixer_heads as usize) as u64;
    let conformer_heads = largest_divisor(config.filters as usize, config.conformer_heads as usize) as u64;

    Cost {
      params: 0,
      // The mixer's attention over `C` tokens of width `T`; the convolutions; the layers; the head.
      macs: (4 * c * t * t + 2 * c * c * t) + s * f * c * k + s * f * f + n_c * macs_block(s, f, 4 * f) + f * d_w,
      // The mixer's norm and softmax; two activations and a norm; the layers; the mean over time.
      elementwise: (c * t + mixer_heads * c * c)
        + 3 * s * f
        + n_c * elementwise_block(s, f, 4 * f, conformer_heads)
        + s * f,
    }
  }

  /// Every value a saved state of the model holds: the learned parameters ([`ClosedForm::params`]) plus the
  /// constant harmonics, `C (degree + 1)^2` values.
  ///
  /// A full state's optimiser moments hold no harmonics, so three tensors of this size bound a full state from
  /// above.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::config::WindowedConfig;
  ///
  /// assert_eq!(WindowedConfig::default().with_text(768).stored_values(), 4_351_680 + 105 * 49);
  /// ```
  #[must_use]
  pub fn stored_values(&self) -> u64 {
    let [c, _, h, ..] = self.sizes();

    self.params() + c * h
  }

  /// The multiply-adds and element operations of one reading of `words` word slots.
  #[must_use]
  pub const fn reading(&self, words: u64) -> Cost {
    let [.., d_w, n_w, p] = self.sizes();
    let l = words;
    let heads = self.config.words.heads as u64;

    if let Some(brain) = &self.config.brain {
      let n_w = if brain.context { n_w } else { 0 };

      // The word stack, then the head on every slot and the pick of the first counted slot.
      return Cost {
        params: 0,
        macs: n_w * macs_block(l, d_w, 4 * d_w) + l * (d_w * p + p * self.text_dim) + l * self.text_dim,
        elementwise: n_w * elementwise_block(l, d_w, 4 * d_w, heads) + l * p + 2 * l,
      };
    }

    Cost {
      params: 0,
      macs: n_w * macs_block(l, d_w, 4 * d_w) + l * d_w + d_w * p + p * self.text_dim,
      elementwise: n_w * elementwise_block(l, d_w, 4 * d_w, heads) + l * d_w + (l + l * d_w) + p,
    }
  }
}

impl ClosedForm for WindowedWithText<'_> {
  fn params(&self) -> u64 {
    self.params_by_part().total()
  }

  /// The electrodes' code once, `C H T`, then every window at the model's fixed length and every reading.
  fn forward(&self, shape: &CostShape<'_>) -> Cost {
    let [_, t, h, ..] = self.sizes();
    let channels = u64::from(shape.channels);
    let window = self.window(channels);
    let windows = shape.window_samples.len() as u64;
    let mut cost = Cost {
      params: self.params(),
      macs: channels * h * t + windows * window.macs,
      elementwise: windows * window.elementwise,
    };

    for words in shape.words_per_reading {
      let reading = self.reading(u64::from(*words));

      cost.macs += reading.macs;
      cost.elementwise += reading.elementwise;
    }

    cost
  }
}

/// The brain front end's learned parameters into a word width of `d_w`, as [`WindowedParams::brain`] writes them.
///
/// # Examples
///
/// ```
/// use the_nn::config::BrainConfig;
/// use the_nn::windowed::brain_params;
///
/// let brain = BrainConfig { subject_layer: false, ..BrainConfig::default() };
///
/// assert_eq!(brain_params(&BrainConfig::default(), 512) - brain_params(&brain, 512), 25 * 270 * 270);
/// ```
#[must_use]
pub const fn brain_params(brain: &BrainConfig, d_w: u64) -> u64 {
  let (d1, d2) = (brain.virtual_channels as u64, brain.width as u64);
  let features = 2 * (brain.fourier as u64) * (brain.fourier as u64);
  let subjects = if brain.subject_layer {
    (brain.subjects as u64 + 1) * d1 * d1
  } else {
    0
  };
  let mut blocks = 0;
  let mut index = 0;

  while index < brain.blocks {
    let inputs = if index == 0 { d1 } else { d2 };

    blocks += (3 * d2 * inputs + d2) + (3 * d2 * d2 + d2) + (6 * d2 * d2 + 2 * d2) + 4 * d2;
    index += 1;
  }

  features * d1 + (d1 * d1 + d1) + subjects + blocks + (2 * d2 * d2 + 2 * d2) + (2 * d2 + 1) + (2 * d2 * d_w + d_w)
}

/// The multiply-adds and element operations of one window of `t` samples over `c` channels through the brain front
/// end into a word width of `d_w`; the sensors' scores, made once per pass, are counted here per window, an upper
/// bound.
const fn brain_window(brain: &BrainConfig, c: u64, t: u64, d_w: u64) -> Cost {
  let (d1, d2) = (brain.virtual_channels as u64, brain.width as u64);
  let features = 2 * (brain.fourier as u64) * (brain.fourier as u64);
  let kernel = BrainConfig::KERNEL as u64;
  let subjects = if brain.subject_layer { d1 * d1 * t } else { 0 };
  let mut blocks = 0;
  let mut index = 0;

  while index < brain.blocks {
    let inputs = if index == 0 { d1 } else { d2 };

    blocks += t * kernel * (d2 * inputs + d2 * d2 + 2 * d2 * d2);
    index += 1;
  }

  Cost {
    params: 0,
    // Scores and the attention; the mix; the subject layer; the blocks; the map out; the pool; the map to words.
    macs: c * features * d1
      + d1 * c * t
      + d1 * d1 * t
      + subjects
      + blocks
      + t * d2 * 2 * d2
      + t * 2 * d2
      + 2 * d2 * d_w,
    // The softmax; per block two norms, two GELUs, the GLU and the residuals; the GELU out; the pool's softmax.
    elementwise: d1 * c + brain.blocks as u64 * 7 * d2 * t + 2 * d2 * t + t,
  }
}
