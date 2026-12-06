//! [`Ladder`]: how ragged window lengths become a bounded set of tile shapes, known before a run starts.

use std::collections::{BTreeMap, BTreeSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_nn::batch::Tile;
use the_nn::config::{EncoderConfig, ModelConfig};

use crate::guard::TrainFrame;
use crate::recipe::{self, WindowSteps};
use crate::sampler::EpochPlan;

/// The default stem's stride: samples per token. A tile of `n` tokens holds [`Tile::samples_for`]`(n)` samples.
pub const STRIDE: usize = StemGeometry::DEFAULT.stride as usize;

/// The default stem's left padding inside a window: zero samples before its first one.
pub const LEAD: usize = StemGeometry::DEFAULT.lead();

/// The stem a feed lays its tiles out for: its kernel and stride, in samples. A window of `n` tokens takes
/// `s n + k - s` samples, the first `(k - s) / 2` of them padding, so the stem makes exactly `n` tokens of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StemGeometry {
  /// The stem's kernel.
  pub kernel: u32,
  /// The stem's stride.
  pub stride: u32,
}

impl Default for StemGeometry {
  fn default() -> Self {
    Self::DEFAULT
  }
}

impl StemGeometry {
  /// The default encoder's stem: kernel 25, stride 4.
  #[expect(
    clippy::cast_possible_truncation,
    reason = "the default kernel and stride are a handful of samples"
  )]
  pub const DEFAULT: Self = Self {
    kernel: Tile::DEFAULT_KERNEL as u32,
    stride: Tile::DEFAULT_STRIDE as u32,
  };

  /// The stem of `config`'s temporal stack; the default one for a model with no stem (the windowed model, whose
  /// windows the feed does not lay out in tiles) or a config that names none.
  #[must_use]
  pub fn of(config: &ModelConfig) -> Self {
    match config {
      ModelConfig::Encoder(encoder) => Self::of_encoder(encoder),
      ModelConfig::Windowed(_) => Self::DEFAULT,
    }
  }

  /// The stem of `encoder`'s temporal stack, the default one where it names none.
  #[must_use]
  pub fn of_encoder(encoder: &EncoderConfig) -> Self {
    Self {
      kernel: encoder.temporal.kernel.unwrap_or(Self::DEFAULT.kernel).max(1),
      stride: encoder.temporal.stride.unwrap_or(Self::DEFAULT.stride).max(1),
    }
  }

  /// Whether this is the default stem.
  #[must_use]
  pub fn is_default(&self) -> bool {
    *self == Self::DEFAULT
  }

  /// Samples a window of `tokens` tokens takes, padding included: `s n + k - s`.
  #[must_use]
  pub const fn samples(self, tokens: usize) -> usize {
    Tile::samples_with(tokens, self.kernel as usize, self.stride as usize)
  }

  /// Zero samples before a window's first one: `(k - s) / 2`, the stem's own lead.
  #[must_use]
  pub const fn lead(self) -> usize {
    self.kernel.saturating_sub(self.stride) as usize / 2
  }

  /// Tokens of a window of `samples` samples: `ceil(samples / s)`.
  #[must_use]
  pub const fn tokens_of(self, samples: u32) -> u32 {
    samples.div_ceil(if self.stride == 0 { 1 } else { self.stride })
  }
}

/// The most padded tokens a tile holds by default: a memory guard.
pub const TILE_TOKENS: u32 = 65_536;

/// How a tile's window count is rounded up.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Rungs {
  /// To the next power of two, at least `min`.
  Pow2 {
    /// The fewest windows a tile holds.
    min: u32,
  },
  /// To the next multiple of the step.
  Step(u32),
}

impl Rungs {
  /// `windows` rounded up to its rung.
  #[must_use]
  pub fn up(self, windows: u32) -> u32 {
    match self {
      Self::Pow2 { min } => windows.max(min).max(1).next_power_of_two(),
      Self::Step(step) => windows.max(1).div_ceil(step.max(1)) * step.max(1),
    }
  }

  /// The largest rung at most `cap`, or the smallest rung when none is.
  #[must_use]
  pub fn down(self, cap: u32) -> u32 {
    match self {
      Self::Pow2 { min } => {
        let floor = if cap == 0 { 0 } else { 1 << cap.ilog2() };

        floor.max(min.max(1).next_power_of_two())
      }
      Self::Step(step) => (cap / step.max(1)).max(1) * step.max(1),
    }
  }
}

/// The shape of one tile: tokens per window (a multiple of the token step) and windows (a rung), for a stem.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Shape {
  /// Tokens per window.
  pub tokens: u32,
  /// Windows in the tile.
  pub windows: u32,
  /// The stem the tile is laid out for; written only when it is not the default one.
  #[serde(default, skip_serializing_if = "StemGeometry::is_default")]
  pub stem: StemGeometry,
}

impl Shape {
  /// Samples per window, the stem's padding included.
  #[must_use]
  pub const fn samples(&self) -> usize {
    self.stem.samples(self.tokens as usize)
  }

  /// Zero samples before each window's first one.
  #[must_use]
  pub const fn lead(&self) -> usize {
    self.stem.lead()
  }
}

/// How ragged lengths become a bounded set of tensor shapes. An execution detail: never keyed.
///
/// Padding is invisible to the maths and dropout masks follow a row's identity, not its place in a tile, so the
/// ladder changes how a step is laid out and nothing it computes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ladder {
  /// A tile's time axis is a multiple of this many tokens.
  pub token_step: u32,
  /// How a tile's window count is rounded up.
  pub windows: Rungs,
  /// The word axis of a batch is a multiple of this.
  pub word_step: u32,
  /// A tile never holds more padded tokens than this, unless one window of its shape is already more.
  pub tile_tokens: u32,
  /// A window of more tokens is refused and counted, never truncated.
  pub max_tokens: u32,
  /// The stem the tiles are laid out for; written only when it is not the default one.
  #[serde(default, skip_serializing_if = "StemGeometry::is_default")]
  pub stem: StemGeometry,
}

impl Default for Ladder {
  fn default() -> Self {
    Self::new(&recipe::Ladder::default(), 256)
  }
}

impl Ladder {
  /// The ladder `exec` describes, for a model of the default stem that reads windows of at most `max_tokens` tokens.
  #[must_use]
  pub fn new(exec: &recipe::Ladder, max_tokens: u32) -> Self {
    let windows = match exec.windows {
      WindowSteps::Pow2 => Rungs::Pow2 { min: 8 },
      WindowSteps::Step64 => Rungs::Step(64),
    };

    Self {
      token_step: exec.token_step.max(1),
      windows,
      word_step: exec.word_step.max(1),
      tile_tokens: TILE_TOKENS,
      max_tokens,
      stem: StemGeometry::DEFAULT,
    }
  }

  /// This ladder, its tiles laid out for `stem`.
  #[must_use]
  pub const fn with_stem(mut self, stem: StemGeometry) -> Self {
    self.stem = stem;
    self
  }

  /// Tokens of a window of `samples` samples under the default stem: `ceil(samples / 4)`.
  #[must_use]
  pub const fn tokens_of(samples: u32) -> u32 {
    StemGeometry::DEFAULT.tokens_of(samples)
  }

  /// Tokens of a window of `samples` samples under this ladder's stem: `ceil(samples / stride)`.
  #[must_use]
  pub const fn tokens(&self, samples: u32) -> u32 {
    self.stem.tokens_of(samples)
  }

  /// The token class of a window of `tokens` tokens: rounded up to the token step.
  #[must_use]
  pub fn token_class(&self, tokens: u32) -> u32 {
    tokens.max(1).div_ceil(self.token_step) * self.token_step
  }

  /// The shape of a tile of `windows` windows of `tokens` tokens each.
  #[must_use]
  pub fn tile(&self, tokens: u32, windows: u32) -> Shape {
    Shape {
      tokens: self.token_class(tokens),
      windows: self.windows.up(windows),
      stem: self.stem,
    }
  }

  /// The most windows one tile of `tokens`-token windows holds under the tile guard: a rung.
  #[must_use]
  pub fn windows_per_tile(&self, tokens: u32) -> u32 {
    self.windows.down(self.tile_tokens / self.token_class(tokens))
  }

  /// Every distinct tile shape the steps of `plan` over `frame` hold, sorted: the shapes a run compiles, known before
  /// it starts. Windows over [`max_tokens`](Self::max_tokens) are refused, as the feed refuses them; a unit training
  /// does not see has no windows.
  #[must_use]
  pub fn shapes(&self, frame: &TrainFrame, plan: &EpochPlan) -> Vec<Shape> {
    let shapes = (0..plan.len())
      .into_par_iter()
      .map(|index| self.batch_shapes(frame, plan.batch(index)))
      .reduce(BTreeSet::new, |mut all, more| {
        all.extend(more);
        all
      });

    shapes.into_iter().collect()
  }

  /// The tile shapes of one batch of `units`: per token class, full tiles of the most windows the guard allows, then
  /// one tile of the rest, as the planner cuts them.
  fn batch_shapes(&self, frame: &TrainFrame, units: &[u32]) -> BTreeSet<Shape> {
    let mut classes: BTreeMap<u32, u32> = BTreeMap::new();

    for &unit in units {
      for &row in frame.members(unit) {
        let tokens = self.tokens(frame.length(row));

        if tokens <= self.max_tokens {
          *classes.entry(self.token_class(tokens)).or_default() += 1;
        }
      }
    }

    let mut shapes = BTreeSet::new();

    for (class, windows) in classes {
      let per_tile = self.windows_per_tile(class).max(1);

      if windows >= per_tile {
        shapes.insert(self.tile(class, per_tile));
      }

      if windows % per_tile > 0 {
        shapes.insert(self.tile(class, windows % per_tile));
      }
    }

    shapes
  }

  /// The word slots of a batch whose longest reading has `words` words: rounded up to the word step.
  #[must_use]
  pub fn words(&self, words: u32) -> u32 {
    words.max(1).div_ceil(self.word_step) * self.word_step
  }
}
