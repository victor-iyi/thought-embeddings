//! The `model` slot: the brain module, the thought encoder and the windowed model, whose configs `the_nn::config`
//! owns.

use the_nn::config::{BrainModuleConfig, EncoderConfig, WindowedConfig};

use super::{FieldInfo, Fields, slot};

// The configs are `the-nn`'s; their rows are written here, beside the slot. A test parses each default text back and
// compares it with the config's own default, so a field added there and not here fails it.
impl Fields for EncoderConfig {
  const FIELDS: &'static [FieldInfo] = &[
    field(
      "degree",
      "u32",
      "6",
      "The highest degree of the spherical-harmonic basis",
    ),
    field("filters", "u32", "32", "Spatial filters made from the basis"),
    field(
      "temporal",
      "StackConfig",
      "{ width = 64, heads = 8, layers = 2, kernel = 25, stride = 4 }",
      "The temporal stack over a window's tokens; its kernel and stride are the stem's",
    ),
    field(
      "words",
      "StackConfig",
      "{ width = 256, heads = 8, layers = 4 }",
      "The word stack over a reading's words; no kernel or stride",
    ),
    field(
      "head",
      "HeadConfig",
      "{ kind = \"plain\", hidden = 512 }",
      "The head that maps a sentence vector into the text encoder's width",
    ),
    field("dropout", "f64", "0.1", "The dropout rate of every site"),
    field(
      "max_tokens",
      "u32",
      "256",
      "The most tokens a window may have; a longer one is refused and counted",
    ),
  ];
}

impl Fields for WindowedConfig {
  const FIELDS: &'static [FieldInfo] = &[
    field(
      "channels",
      "u32",
      "105",
      "The channel count the model is tied to; 0 takes the frame's kept channels",
    ),
    field(
      "window",
      "u32",
      "350",
      "The fixed window, in samples, of every word slot",
    ),
    field(
      "degree",
      "u32",
      "6",
      "The degree of the harmonic encoding on the electrode axis",
    ),
    field(
      "mixer_heads",
      "u32",
      "8",
      "Heads of the spatial mixer's attention over the electrodes",
    ),
    field("filters", "u32", "40", "Filters of the raw conformer"),
    field(
      "kernel",
      "u32",
      "25",
      "The temporal kernel of the conformer's first convolution",
    ),
    field(
      "conformer_heads",
      "u32",
      "8",
      "Heads of the conformer's transformer layers",
    ),
    field("conformer_layers", "u32", "2", "The conformer's transformer layers"),
    field(
      "words",
      "StackConfig",
      "{ width = 256, heads = 8, layers = 4 }",
      "The word transformer",
    ),
    field(
      "head",
      "HeadConfig",
      "{ kind = \"plain\", hidden = 512 }",
      "The projection head",
    ),
    field("dropout", "f64", "0.1", "The dropout rate of every site"),
  ];
}

impl Fields for BrainModuleConfig {
  const FIELDS: &'static [FieldInfo] = &[
    field(
      "channels",
      "u32",
      "105",
      "The channel count the model is tied to; 0 takes the frame's kept channels",
    ),
    field(
      "window",
      "u32",
      "60",
      "The fixed window, in samples, of every word: 0.6 s at 100 Hz",
    ),
    field(
      "brain",
      "BrainConfig",
      "{ virtual_channels = 270, fourier = 32, spatial_dropout = 0.2, subject_layer = true, subjects = 24, \
       subject_dropout = 0.1, blocks = 5, width = 320, context = true, shift = 4, gain = 0.1 }",
      "The front end: spatial attention, subject layer, dilated blocks, word context and the training augmentations",
    ),
    field(
      "words",
      "StackConfig",
      "{ width = 512, heads = 8, layers = 4 }",
      "The word transformer over the words of a reading",
    ),
    field(
      "head",
      "HeadConfig",
      "{ kind = \"plain\", hidden = 512 }",
      "The per-word head into the target width",
    ),
    field("dropout", "f64", "0.1", "The dropout rate of every dropout site"),
  ];
}

/// A [`FieldInfo`] row.
const fn field(name: &'static str, kind: &'static str, default: &'static str, doc: &'static str) -> FieldInfo {
  FieldInfo {
    name,
    kind,
    default,
    doc,
  }
}

slot! {
  /// The `model` slot: what turns a reading's epochs into one vector.
  pub enum ModelPart in Model {
    /// The brain module.
    BrainModule(BrainModuleConfig) = "brainmodule", version 1, requires [MontagePositions],
      "The windowed model with spatial attention on sensor positions, a subject layer, dilated convolutions and a \
       per-word head";
    /// The thought encoder.
    Encoder(EncoderConfig) = "encoder", version 2, requires [MontagePositions],
      "The thought encoder: a harmonic montage basis, a temporal stack per window, a word stack per reading";
    /// The windowed model.
    Windowed(WindowedConfig) = "windowed", version 3, requires [MontagePositions],
      "The windowed model: one fixed window per word slot, attention across the electrodes, a conformer over time";
  }
}

impl Default for ModelPart {
  fn default() -> Self {
    Self::Encoder(EncoderConfig::default())
  }
}

impl ModelPart {
  /// The config as `the-nn` builds it.
  #[must_use]
  pub fn config(&self) -> the_nn::config::ModelConfig {
    match self {
      Self::BrainModule(config) => the_nn::config::ModelConfig::Windowed(config.windowed()),
      Self::Encoder(config) => the_nn::config::ModelConfig::Encoder(config.clone()),
      Self::Windowed(config) => the_nn::config::ModelConfig::Windowed(config.clone()),
    }
  }

  /// Whether a windowed model leaves its channel count to the frame (`channels = 0`): a recipe that runs on any
  /// montage's kept channels, such as the EOG channels alone, whose count each dataset decides.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::Recipe;
  ///
  /// let recipe = Recipe::parse("[text]\nmodel = \"tiny-bert\"\n[model]\nkind = \"windowed\"\nchannels = 0\n")?;
  ///
  /// assert!(recipe.model.channels_from_frame());
  ///
  /// let encoder = Recipe::parse("[text]\nmodel = \"tiny-bert\"\n")?;
  ///
  /// assert!(!encoder.model.channels_from_frame(), "the encoder has no channel count");
  /// # Ok::<(), the_train::error::TrainError>(())
  /// ```
  #[must_use]
  pub const fn channels_from_frame(&self) -> bool {
    match self {
      Self::BrainModule(config) => config.channels == 0,
      Self::Windowed(config) => config.channels == 0,
      Self::Encoder(_) => false,
    }
  }
}
