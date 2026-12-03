//! The brain module's sizes: the options that turn the windowed model into a word decoder with position-conditioned
//! spatial attention, a subject layer, dilated convolutions, an attention pool over time and a per-word head.

use serde::{Deserialize, Serialize};

use super::{HeadConfig, StackConfig, WindowedConfig, check, check_rate};
use crate::error::NnError;

/// The options of the windowed model's brain front end, in place of its spatial mixer and conformer.
///
/// ```text
/// window [C, T] -> shift, gain -> spatial attention over 2D positions (Fourier, K) -> [D1, T] -> 1x1 conv
///   -> subject layer (per subject D1 x D1, identity at start; one unknown slot) -> 5 dilated GLU blocks -> [D2, T]
///   -> 1x1 conv to 2 D2, GELU -> attention pool over time -> linear to the word width
/// ```
///
/// # Examples
///
/// ```
/// use the_nn::config::BrainConfig;
///
/// let brain = BrainConfig::default();
///
/// assert_eq!((brain.virtual_channels, brain.fourier, brain.blocks, brain.width), (270, 32, 5, 320));
/// assert!(brain.validate().is_ok());
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BrainConfig {
  /// Virtual channels the spatial attention makes, `D1`.
  pub virtual_channels: u32,
  /// Fourier frequencies per axis of the 2D positions, `K`: `2 K^2` features per sensor.
  pub fourier: u32,
  /// The radius, in the unit square of positions, of the sensors dropped around one random point per window.
  pub spatial_dropout: f64,
  /// Whether the subject layer is on.
  pub subject_layer: bool,
  /// Known subject slots; one more slot, the unknown one, serves any subject without a slot.
  pub subjects: u32,
  /// The share of training windows sent through the unknown slot, so it learns to serve an unseen subject.
  pub subject_dropout: f64,
  /// Dilated residual blocks.
  pub blocks: u32,
  /// The blocks' width, `D2`.
  pub width: u32,
  /// Whether the word transformer runs over the words of a reading; off, each word is decoded alone.
  pub context: bool,
  /// The largest time shift, in samples, drawn per training window.
  pub shift: u32,
  /// The largest change of each channel's gain per training window: gains are drawn in `[1 - gain, 1 + gain]`.
  pub gain: f64,
}

impl BrainConfig {
  /// The version of the brain front end's definition; bumped by hand when a field or its meaning changes.
  pub const VERSION: u32 = 1;

  /// The kernel of every dilated convolution.
  pub const KERNEL: usize = 3;

  /// The Fourier features of one sensor, `2 K^2`.
  #[must_use]
  pub const fn features(&self) -> usize {
    2 * (self.fourier as usize) * (self.fourier as usize)
  }

  /// The subject slots the layer holds: the known ones and the unknown one.
  #[must_use]
  pub const fn slots(&self) -> usize {
    self.subjects as usize + 1
  }

  /// The two dilations of block `block`: `2^(2k mod 5)` and `2^((2k + 1) mod 5)`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::config::BrainConfig;
  ///
  /// let dilations: Vec<[usize; 2]> = (0..5).map(BrainConfig::dilations).collect();
  ///
  /// assert_eq!(dilations, [[1, 2], [4, 8], [16, 1], [2, 4], [8, 16]]);
  /// ```
  #[must_use]
  pub const fn dilations(block: u32) -> [usize; 2] {
    [1 << ((2 * block) % 5), 1 << ((2 * block + 1) % 5)]
  }

  /// Checks every size the front end is built from.
  ///
  /// # Errors
  ///
  /// [`ConfigError::Invalid`](super::ConfigError::Invalid) naming the first field no front end can be built from.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::config::BrainConfig;
  ///
  /// let wrong = BrainConfig { fourier: 0, ..BrainConfig::default() };
  ///
  /// assert!(wrong.validate().unwrap_err().to_string().contains("brain.fourier"));
  /// ```
  pub fn validate(&self) -> Result<(), NnError> {
    for (value, field) in [
      (self.virtual_channels, "brain.virtual_channels"),
      (self.fourier, "brain.fourier"),
      (self.blocks, "brain.blocks"),
      (self.width, "brain.width"),
    ] {
      check(value > 0, field, "must be at least 1")?;
    }

    check(
      self.fourier <= MAX_FOURIER,
      "brain.fourier",
      &format!("must be at most {MAX_FOURIER}"),
    )?;
    check(
      self.spatial_dropout.is_finite() && (0.0..1.0).contains(&self.spatial_dropout),
      "brain.spatial_dropout",
      "must be at least 0 and below 1",
    )?;
    check_rate(self.subject_dropout, "brain.subject_dropout")?;

    check(
      self.gain.is_finite() && (0.0..1.0).contains(&self.gain),
      "brain.gain",
      "must be at least 0 and below 1",
    )
  }
}

impl Default for BrainConfig {
  fn default() -> Self {
    Self {
      virtual_channels: 270,
      fourier: 32,
      spatial_dropout: 0.2,
      subject_layer: true,
      subjects: DEFAULT_SUBJECTS,
      subject_dropout: 0.1,
      blocks: 5,
      width: 320,
      context: true,
      shift: 4,
      gain: 0.1,
    }
  }
}

// A typo of a frequency count builds a basis of `2 K^2` features per sensor; 64 is far above any montage's need.
/// The most Fourier frequencies per axis a config may name.
pub const MAX_FOURIER: u32 = 64;

// Enough known slots for every subject of either dataset in the registry today; a recipe sets its own.
/// The known subject slots of a default brain front end.
pub const DEFAULT_SUBJECTS: u32 = 24;

/// The `brainmodule` model a recipe names: the windowed model with the brain front end and a per-word head.
///
/// Its table is the windowed model's sizes that the front end reads (channels, window, the word transformer, the
/// head, dropout) beside the [`BrainConfig`] fields; [`windowed`](Self::windowed) lowers it to the
/// [`WindowedConfig`] the model is built from.
///
/// # Examples
///
/// ```
/// use the_nn::config::BrainModuleConfig;
///
/// let config = BrainModuleConfig::default();
/// let windowed = config.windowed();
///
/// assert_eq!((config.channels, config.window, config.words.width), (105, 60, 512));
/// assert_eq!(windowed.brain, Some(config.brain));
/// assert!(windowed.validate().is_ok());
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BrainModuleConfig {
  /// The channel count the model is tied to.
  #[serde(default = "brain_defaults::channels")]
  pub channels: u32,
  /// The fixed window, in samples, of every word.
  #[serde(default = "brain_defaults::window")]
  pub window: u32,
  /// The front end, as a `brain = { ... }` table.
  #[serde(default)]
  pub brain: BrainConfig,
  /// The word transformer over the words of a reading.
  #[serde(default = "brain_defaults::words")]
  pub words: StackConfig,
  /// The per-word head into the target width.
  #[serde(default)]
  pub head: HeadConfig,
  /// The dropout rate of every dropout site.
  #[serde(default = "brain_defaults::dropout")]
  pub dropout: f64,
}

impl BrainModuleConfig {
  /// The windowed model this config builds: its sizes, the front end set, and the windowed fields the front end
  /// does not read at their defaults.
  #[must_use]
  pub fn windowed(&self) -> WindowedConfig {
    WindowedConfig {
      channels: self.channels,
      window: self.window,
      words: self.words,
      head: self.head,
      dropout: self.dropout,
      brain: Some(self.brain),
      kernel: WindowedConfig::default().kernel.min(self.window),
      ..WindowedConfig::default()
    }
  }

  /// Checks every size the model is built from.
  ///
  /// # Errors
  ///
  /// [`ConfigError::Invalid`](super::ConfigError::Invalid) naming the first field no model can be built from.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_nn::config::BrainModuleConfig;
  ///
  /// assert!(BrainModuleConfig { window: 0, ..BrainModuleConfig::default() }.validate().is_err());
  /// ```
  pub fn validate(&self) -> Result<(), NnError> {
    self.windowed().validate()
  }
}

impl Default for BrainModuleConfig {
  fn default() -> Self {
    Self {
      channels: brain_defaults::channels(),
      window: brain_defaults::window(),
      brain: BrainConfig::default(),
      words: brain_defaults::words(),
      head: HeadConfig::default(),
      dropout: brain_defaults::dropout(),
    }
  }
}

/// The brain module's defaults: a 105-channel cap read at 100 Hz, 0.6 s from each word's onset.
mod brain_defaults {
  use super::StackConfig;

  /// 105 channels.
  pub(super) const fn channels() -> u32 {
    105
  }

  /// 60 samples: 0.6 s at 100 Hz.
  pub(super) const fn window() -> u32 {
    60
  }

  /// The word transformer: width 512, 8 heads, 4 layers.
  pub(super) const fn words() -> StackConfig {
    StackConfig {
      width: 512,
      heads: 8,
      layers: 4,
      kernel: None,
      stride: None,
    }
  }

  /// Rate 0.1 at every site.
  pub(super) const fn dropout() -> f64 {
    0.1
  }
}
