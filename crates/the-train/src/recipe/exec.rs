//! The two plain tables of a recipe: `[budget]`, which is keyed, and `[exec]`, how a run executes, which never is.

use serde::{Deserialize, Serialize};
use the_compute::Autotune;

use crate::parts::part;

part! {
  /// How long a run trains.
  pub struct Budget {
    epochs: u32 = 40, "40", "Passes over the training readings";
    patience: u32 = 0, "0", "Evaluations without improvement before stopping; 0 never stops early";
  }
}

/// How the feed brings batches to the device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeedMode {
  /// Resident when the samples fit the device's memory rule, else stream.
  #[default]
  Auto,
  /// Every sample on the device once; batches gathered there.
  Resident,
  /// Batches packed on the host and uploaded one by one.
  Stream,
}

impl FeedMode {
  /// Every mode, in declaration order.
  pub const ALL: [Self; 3] = [Self::Auto, Self::Resident, Self::Stream];

  /// The mode's name, as a recipe writes it.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Auto => "auto",
      Self::Resident => "resident",
      Self::Stream => "stream",
    }
  }
}

/// Where the dropout masks are drawn: the same bits from either.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskSource {
  /// On the host, uploaded with the batch.
  #[default]
  Host,
  /// On the device.
  Device,
}

/// How the window count of a batch shape is rounded up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WindowSteps {
  /// To the next power of two.
  #[default]
  Pow2,
  /// To the next multiple of 64.
  Step64,
}

/// Which checkpoints a run keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Keep {
  /// The best by the selection metric.
  #[default]
  Best,
  /// The last.
  Last,
  /// Every one.
  All,
}

impl Keep {
  /// Every choice, in declaration order.
  pub const ALL: [Self; 3] = [Self::Best, Self::Last, Self::All];

  /// The choice's name, as a recipe writes it.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Best => "best",
      Self::Last => "last",
      Self::All => "all",
    }
  }
}

/// Where a run is evaluated.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalDevice {
  /// On the device it trains on.
  #[default]
  Same,
  /// On the host, through Flex.
  Flex,
}

part! {
  /// The batch shapes a run compiles for: each size rounded up to a step.
  pub struct Ladder {
    token_step: u32 = 16, "16", "Tokens per window are rounded up to a multiple of this";
    windows: WindowSteps = WindowSteps::Pow2, "\"pow2\"", "How windows per batch are rounded up";
    word_step: u32 = 8, "8", "Words per reading are rounded up to a multiple of this";
  }
}

part! {
  /// How often a run checkpoints, and what it keeps.
  pub struct Checkpoint {
    secs: u64 = 600, "600", "Seconds between two states";
    keep: Keep = Keep::Best, "\"best\"", "Which checkpoints are kept: best, last or all";
  }
}

part! {
  /// How to run a recipe: never part of a key, recorded in every card.
  pub struct Exec {
    device: String = "auto".to_owned(), "\"auto\"", "The device, as `the devices` names it; auto picks one";
    feed: FeedMode = FeedMode::Auto, "\"auto\"", "auto, resident or stream";
    feed_threads: u32 = 0, "0", "Threads that pack batches; 0 is max(2, cores / 4)";
    prefetch: u32 = 2, "2", "Batches packed ahead of the device";
    ladder: Ladder = Ladder::default(), "{ token_step = 16, windows = \"pow2\", word_step = 8 }",
      "The batch shapes a run compiles for";
    masks: MaskSource = MaskSource::Host, "\"host\"", "Where dropout masks are drawn: host or device";
    checkpoint: Checkpoint = Checkpoint::default(), "{ secs = 600, keep = \"best\" }",
      "How often a run checkpoints, and what it keeps";
    log_every: u32 = 10, "10", "Updates between two logged lines";
    autotune: Autotune = Autotune::Minimal, "\"minimal\"", "How hard kernels are tuned: minimal or balanced";
    tier_every: u32 = 0, "0",
      "0: only stop, pause and end states reach a tier; N: also every N-th cadence state";
    slots: u32 = 1, "1", "Runs a device trains at once";
    eval_device: EvalDevice = EvalDevice::Same, "\"same\"", "Where a run is evaluated: same or flex";
  }
}

impl Exec {
  /// The device the recipe names, or `None` for `auto`, which leaves the choice to the build.
  #[must_use]
  pub fn requested_device(&self) -> Option<&str> {
    Some(self.device.as_str()).filter(|&named| named != "auto")
  }
}

#[cfg(test)]
mod tests {
  use super::{FeedMode, Keep};

  #[test]
  fn every_feed_mode_and_keep_is_listed_once_by_the_name_a_recipe_writes() -> Result<(), serde_json::Error> {
    for mode in FeedMode::ALL {
      assert_eq!(serde_json::to_value(mode)?, mode.name());
      assert_eq!(FeedMode::ALL.iter().filter(|other| **other == mode).count(), 1);
    }

    for keep in Keep::ALL {
      assert_eq!(serde_json::to_value(keep)?, keep.name());
      assert_eq!(Keep::ALL.iter().filter(|other| **other == keep).count(), 1);
    }

    Ok(())
  }
}
