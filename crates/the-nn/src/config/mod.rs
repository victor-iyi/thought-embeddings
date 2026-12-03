//! Model configurations: the `[model]` table of a recipe, read with defaults, refused when it names an unknown field,
//! and checked before anything is built.

mod brain;
mod shapes;

use serde::{Deserialize, Serialize};
use the_store::Closed;

pub use brain::{BrainConfig, BrainModuleConfig, DEFAULT_SUBJECTS, MAX_FOURIER};
pub use shapes::ParamShape;

use crate::error::NnError;

/// The errors of the `config` module.
///
/// # Examples
///
/// ```
/// use the_nn::config::ConfigError;
///
/// let error = ConfigError::Invalid { field: "temporal.heads".to_owned(), reason: "must be at least 1".to_owned() };
///
/// assert_eq!(error.to_string(), "the model config's `temporal.heads` must be at least 1");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
  /// A field holds a value no model can be built from; the message names the field and the rule.
  #[error("the model config's `{field}` {reason}")]
  Invalid {
    /// The field, as a recipe names it (`temporal.heads`).
    field: String,
    /// What is wrong with its value.
    reason: String,
  },
}

/// Every model a recipe can name, chosen by `kind`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelConfig {
  /// The thought encoder.
  Encoder(EncoderConfig),
  /// The windowed model: one fixed window per word slot.
  Windowed(WindowedConfig),
}

/// Which model a [`ModelConfig`] builds: its `kind` tag, as a recipe names it.
///
/// # Examples
///
/// ```
/// use the_nn::config::{ModelConfig, ModelKind, WindowedConfig};
///
/// assert_eq!(ModelConfig::Windowed(WindowedConfig::default()).kind(), ModelKind::Windowed);
/// assert_eq!(ModelKind::NAMES, ModelConfig::KINDS);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
  /// [`ModelConfig::Encoder`].
  Encoder,
  /// [`ModelConfig::Windowed`].
  Windowed,
}

impl ModelConfig {
  /// The `kind` of every model a recipe can name, in declaration order.
  pub const KINDS: [&str; 2] = ModelKind::NAMES;

  /// This model's `kind`, as a recipe names it.
  #[must_use]
  pub const fn kind(&self) -> ModelKind {
    match self {
      Self::Encoder(_) => ModelKind::Encoder,
      Self::Windowed(_) => ModelKind::Windowed,
    }
  }

  /// Checks every field a model would be built from.
  ///
  /// # Errors
  ///
  /// [`ConfigError::Invalid`] naming the first field no model can be built from.
  pub fn validate(&self) -> Result<(), NnError> {
    match self {
      Self::Encoder(config) => config.validate(),
      Self::Windowed(config) => config.validate(),
    }
  }
}

impl Default for ModelConfig {
  fn default() -> Self {
    Self::Encoder(EncoderConfig::default())
  }
}

/// The thought encoder's sizes: harmonic degree, spatial filters, the two rotary stacks, the head, dropout and the
/// longest window it takes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EncoderConfig {
  /// The highest degree of the spherical-harmonic basis; `(degree + 1)^2` basis functions.
  #[serde(default = "defaults::degree")]
  pub degree: u32,
  /// Spatial filters made from the basis.
  #[serde(default = "defaults::filters")]
  pub filters: u32,
  /// The temporal stack over tokens of a window; its `kernel` and `stride` are the stem's.
  #[serde(default = "StackConfig::temporal")]
  pub temporal: StackConfig,
  /// The word stack over the words of a reading; no `kernel` or `stride`.
  #[serde(default = "StackConfig::words")]
  pub words: StackConfig,
  /// The head that maps a sentence vector into the text encoder's width.
  #[serde(default)]
  pub head: HeadConfig,
  /// The dropout rate of every site.
  #[serde(default = "defaults::dropout")]
  pub dropout: f64,
  /// The most tokens a window may have; a longer window is refused and counted.
  #[serde(default = "defaults::max_tokens")]
  pub max_tokens: u32,
}

impl EncoderConfig {
  /// The version of the encoder's definition; bumped by hand when a field or its meaning changes.
  pub const VERSION: u32 = 1;

  /// The width of the harmonic basis, `(degree + 1)^2`.
  #[must_use]
  pub const fn harmonics(&self) -> usize {
    let side = self.degree as usize + 1;

    side * side
  }

  /// Checks every size the encoder is built from.
  ///
  /// # Errors
  ///
  /// [`ConfigError::Invalid`] naming the first field no encoder can be built from.
  pub fn validate(&self) -> Result<(), NnError> {
    check(
      self.degree <= MAX_DEGREE,
      "degree",
      &format!("must be at most {MAX_DEGREE}"),
    )?;
    check(self.filters > 0, "filters", "must be at least 1")?;
    self.temporal.validate("temporal")?;
    self.words.validate("words")?;
    check(
      self.temporal.kernel.is_some_and(|kernel| kernel > 0),
      "temporal.kernel",
      "must be given and at least 1 (it is the stem's kernel)",
    )?;
    check(
      self.temporal.stride.is_some_and(|stride| stride > 0),
      "temporal.stride",
      "must be given and at least 1 (it is the stem's stride)",
    )?;
    check(
      self
        .temporal
        .stride
        .zip(self.temporal.kernel)
        .is_some_and(|(stride, kernel)| stride <= kernel),
      "temporal.stride",
      "must be at most temporal.kernel (the stem's tokens must cover every sample)",
    )?;
    check(
      self.words.kernel.is_none() && self.words.stride.is_none(),
      "words",
      "takes no kernel or stride: the word stack has no stem",
    )?;
    self.head.validate()?;
    check_rate(self.dropout, "dropout")?;

    check(self.max_tokens > 0, "max_tokens", "must be at least 1")
  }
}

impl Default for EncoderConfig {
  fn default() -> Self {
    Self {
      degree: defaults::degree(),
      filters: defaults::filters(),
      temporal: StackConfig::temporal(),
      words: StackConfig::words(),
      head: HeadConfig::default(),
      dropout: defaults::dropout(),
      max_tokens: defaults::max_tokens(),
    }
  }
}

/// One stack of pre-norm rotary blocks; the feed-forward width is four times `width`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StackConfig {
  /// The model width of every block.
  pub width: u32,
  /// Attention heads; `width` must be a multiple of it.
  pub heads: u32,
  /// Blocks in the stack.
  pub layers: u32,
  /// The stem's kernel, for the temporal stack only.
  #[serde(default)]
  pub kernel: Option<u32>,
  /// The stem's stride, for the temporal stack only.
  #[serde(default)]
  pub stride: Option<u32>,
}

impl StackConfig {
  /// The version of a stack's definition; bumped by hand when a field or its meaning changes.
  pub const VERSION: u32 = 1;

  /// The default temporal stack: width 64, 8 heads, 2 layers, a stem of kernel 25 and stride 4.
  #[must_use]
  pub const fn temporal() -> Self {
    Self {
      width: 64,
      heads: 8,
      layers: 2,
      kernel: Some(25),
      stride: Some(4),
    }
  }

  /// The default word stack: width 256, 8 heads, 4 layers.
  #[must_use]
  pub const fn words() -> Self {
    Self {
      width: 256,
      heads: 8,
      layers: 4,
      kernel: None,
      stride: None,
    }
  }

  /// The feed-forward width of every block: four times the model width.
  #[must_use]
  pub const fn feed_forward(&self) -> usize {
    4 * self.width as usize
  }

  /// The width of one attention head.
  #[must_use]
  pub const fn head_width(&self) -> usize {
    match self.width.checked_div(self.heads) {
      Some(width) => width as usize,
      None => 0,
    }
  }

  /// Checks the sizes of one stack; `name` is its field in the recipe.
  ///
  /// # Errors
  ///
  /// [`ConfigError::Invalid`] naming the first field no stack can be built from.
  pub fn validate(&self, name: &str) -> Result<(), NnError> {
    check(self.width > 0, &format!("{name}.width"), "must be at least 1")?;
    check(self.heads > 0, &format!("{name}.heads"), "must be at least 1")?;
    check(
      self.width.is_multiple_of(self.heads),
      &format!("{name}.width"),
      &format!("must be a multiple of {name}.heads ({})", self.heads),
    )?;

    check(self.layers > 0, &format!("{name}.layers"), "must be at least 1")
  }
}

/// The head that maps a sentence vector into the text encoder's width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum HeadConfig {
  /// `Linear`, GELU, `Linear`.
  Plain {
    /// The width between the two maps.
    hidden: u32,
  },
}

impl HeadConfig {
  /// The version of the head's definition; bumped by hand when a field or its meaning changes.
  pub const VERSION: u32 = 1;

  /// Checks the head's sizes.
  ///
  /// # Errors
  ///
  /// [`ConfigError::Invalid`] when a width is zero.
  pub fn validate(&self) -> Result<(), NnError> {
    match self {
      Self::Plain { hidden } => check(*hidden > 0, "head.hidden", "must be at least 1"),
    }
  }
}

impl Default for HeadConfig {
  fn default() -> Self {
    Self::Plain { hidden: 512 }
  }
}

/// The windowed model: one fixed window of `window` samples over `channels` electrodes per word slot, a spatial mixer,
/// a conformer over time, then the word stack, pool and head.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WindowedConfig {
  /// The channel count the model is tied to.
  #[serde(default = "windowed::channels")]
  pub channels: u32,
  /// The fixed window, in samples, of every word slot.
  #[serde(default = "windowed::window")]
  pub window: u32,
  /// The degree of the harmonic encoding on the electrode axis.
  #[serde(default = "defaults::degree")]
  pub degree: u32,
  /// Heads of the spatial mixer's attention over the electrodes.
  #[serde(default = "windowed::mixer_heads")]
  pub mixer_heads: u32,
  /// Filters of the raw conformer.
  #[serde(default = "windowed::filters")]
  pub filters: u32,
  /// The temporal kernel of the conformer's first convolution.
  #[serde(default = "windowed::kernel")]
  pub kernel: u32,
  /// Heads of the conformer's transformer layers.
  #[serde(default = "windowed::conformer_heads")]
  pub conformer_heads: u32,
  /// The conformer's transformer layers.
  #[serde(default = "windowed::conformer_layers")]
  pub conformer_layers: u32,
  /// The word transformer.
  #[serde(default = "StackConfig::words")]
  pub words: StackConfig,
  /// The projection head.
  #[serde(default)]
  pub head: HeadConfig,
  /// The dropout rate of every site.
  #[serde(default = "defaults::dropout")]
  pub dropout: f64,
  /// The brain front end in place of the spatial mixer and the conformer, with a per-word head; none by default.
  ///
  /// Left out of the keyed form when unset, so a windowed recipe keeps its key.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub brain: Option<BrainConfig>,
}

impl WindowedConfig {
  /// The version of the model's definition; bumped by hand when a field or its meaning changes.
  pub const VERSION: u32 = 1;

  /// Checks every size the model is built from.
  ///
  /// # Errors
  ///
  /// [`ConfigError::Invalid`] naming the first field no model can be built from.
  pub fn validate(&self) -> Result<(), NnError> {
    for (value, field) in [
      (self.channels, "channels"),
      (self.window, "window"),
      (self.mixer_heads, "mixer_heads"),
      (self.filters, "filters"),
      (self.kernel, "kernel"),
      (self.conformer_heads, "conformer_heads"),
      (self.conformer_layers, "conformer_layers"),
    ] {
      check(value > 0, field, "must be at least 1")?;
    }

    check(
      self.degree <= MAX_DEGREE,
      "degree",
      &format!("must be at most {MAX_DEGREE}"),
    )?;
    check(
      self.kernel <= self.window,
      "kernel",
      &format!("must fit the window ({})", self.window),
    )?;
    self.words.validate("words")?;
    self.head.validate()?;

    if let Some(brain) = &self.brain {
      brain.validate()?;
    }

    check_rate(self.dropout, "dropout")
  }
}

impl Default for WindowedConfig {
  fn default() -> Self {
    Self {
      channels: windowed::channels(),
      window: windowed::window(),
      degree: defaults::degree(),
      mixer_heads: windowed::mixer_heads(),
      filters: windowed::filters(),
      kernel: windowed::kernel(),
      conformer_heads: windowed::conformer_heads(),
      conformer_layers: windowed::conformer_layers(),
      words: StackConfig::words(),
      head: HeadConfig::default(),
      dropout: defaults::dropout(),
      brain: None,
    }
  }
}

// The basis is evaluated by a recurrence whose factorial ratios stay finite far beyond this; the cap only refuses a
// typo that would build a basis wider than any montage has channels to fit.
/// The highest harmonic degree a config may name.
pub const MAX_DEGREE: u32 = 20;

/// The defaults the encoder and the windowed model share.
mod defaults {
  /// Degree 6: 49 basis functions.
  pub(super) const fn degree() -> u32 {
    6
  }

  /// 32 spatial filters.
  pub(super) const fn filters() -> u32 {
    32
  }

  /// Rate 0.1 at every site.
  pub(super) const fn dropout() -> f64 {
    0.1
  }

  /// 256 tokens: windows of up to 1,024 samples at stride 4.
  pub(super) const fn max_tokens() -> u32 {
    256
  }
}

/// The windowed model's defaults, sized for a 105-channel cap at 500 Hz; a recipe sets the channels and the window
/// for its frame.
mod windowed {
  /// 105 channels: a 105-channel cap.
  pub(super) const fn channels() -> u32 {
    105
  }

  /// 350 samples per word slot: 700 ms at 500 Hz.
  pub(super) const fn window() -> u32 {
    350
  }

  /// 8 heads asked of the spatial mixer, lowered to the largest divisor of the window.
  pub(super) const fn mixer_heads() -> u32 {
    8
  }

  /// 40 conformer filters.
  pub(super) const fn filters() -> u32 {
    40
  }

  /// A temporal kernel of 25 samples.
  pub(super) const fn kernel() -> u32 {
    25
  }

  /// 8 heads asked of the conformer, lowered to the largest divisor of its filters.
  pub(super) const fn conformer_heads() -> u32 {
    8
  }

  /// 2 conformer layers.
  pub(super) const fn conformer_layers() -> u32 {
    2
  }
}

/// `Ok` when `holds`, else [`ConfigError::Invalid`] for `field`.
fn check(holds: bool, field: &str, reason: &str) -> Result<(), NnError> {
  if holds {
    return Ok(());
  }

  Err(
    ConfigError::Invalid {
      field: field.to_owned(),
      reason: reason.to_owned(),
    }
    .into(),
  )
}

/// A dropout rate must be finite, at least 0 and below 1.
fn check_rate(rate: f64, field: &str) -> Result<(), NnError> {
  check((0.0..1.0).contains(&rate), field, "must be at least 0 and below 1")
}

#[cfg(test)]
mod tests;
