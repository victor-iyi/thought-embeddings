//! The two plain tables of a recipe: `[budget]`, which is keyed, and `[exec]`, how a run executes, which never is.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use the_compute::{Autotune, ComputeError, DeviceSpec};
use the_store::Closed;

use crate::parts::part;

part! {
  /// How long a run trains.
  pub struct Budget {
    epochs: u32 = 40, "40", "Passes over the training readings";
    patience: u32 = 0, "0", "Evaluations without improvement before stopping; 0 never stops early";
  }
}

// A card keeps the recipe as written, so the device keeps its spelling (`metal`, not the `metal:0` it means). A name
// this build cannot parse still reads back, so a stored card or recipe stays readable; it fails when it is resolved.
/// A device as a recipe names it: `auto`, or a backend with an optional `:INDEX`, checked when it is resolved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceName {
  /// The name as written.
  text: Box<str>,
  /// What it names, or `None` when this build names no such device.
  spec: Option<DeviceSpec>,
}

impl DeviceName {
  /// `auto`: the build picks the device.
  #[must_use]
  pub fn auto() -> Self {
    Self {
      text: "auto".into(),
      spec: Some(DeviceSpec::Auto),
    }
  }

  /// Keeps any text, parsed now if it can be; [`DeviceName::spec`] reports the failure.
  #[must_use]
  pub fn lenient(text: &str) -> Self {
    Self {
      spec: text.parse().ok(),
      text: text.into(),
    }
  }

  /// What the name names.
  ///
  /// # Errors
  ///
  /// [`ComputeError`] when this build names no such device.
  pub fn spec(&self) -> Result<DeviceSpec, ComputeError> {
    match self.spec {
      Some(spec) => Ok(spec),
      None => self.text.parse(),
    }
  }

  /// The name as written.
  #[must_use]
  pub fn as_str(&self) -> &str {
    &self.text
  }
}

impl FromStr for DeviceName {
  type Err = ComputeError;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    Ok(Self {
      spec: Some(text.parse()?),
      text: text.into(),
    })
  }
}

impl fmt::Display for DeviceName {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.pad(&self.text)
  }
}

impl Serialize for DeviceName {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&self.text)
  }
}

impl<'de> Deserialize<'de> for DeviceName {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    let text = <std::borrow::Cow<'de, str>>::deserialize(deserializer)?;

    Ok(Self::lenient(&text))
  }
}

/// How the feed brings batches to the device; a mode's name is how a recipe writes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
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

/// Which checkpoints a run keeps; a choice's name is how a recipe writes it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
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
    device: DeviceName = DeviceName::auto(), "\"auto\"", "The device, as `the devices` names it; auto picks one";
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
  ///
  /// # Errors
  ///
  /// [`ComputeError`] when the recipe names a device this build has not.
  pub fn requested_device(&self) -> Result<Option<DeviceSpec>, ComputeError> {
    Ok(match self.device.spec()? {
      DeviceSpec::Auto => None,
      spec @ DeviceSpec::Named(_) => Some(spec),
    })
  }
}

#[cfg(test)]
mod tests {
  use the_compute::{Backend, DeviceId, DeviceSpec};

  use super::{DeviceName, Exec, FeedMode, Keep};

  #[test]
  fn a_device_keeps_the_spelling_a_card_holds_and_names_its_spec() -> Result<(), Box<dyn std::error::Error>> {
    let exec = Exec::default();

    assert_eq!(serde_json::to_value(&exec)?["device"], "auto");
    assert_eq!(exec.requested_device()?, None);

    let metal: DeviceName = serde_json::from_str(r#""metal""#)?;

    assert_eq!(serde_json::to_string(&metal)?, r#""metal""#, "written as it was read");
    assert_eq!(metal.spec()?, DeviceSpec::Named(DeviceId::new(Backend::Metal, 0)));
    assert!(
      "cpu".parse::<DeviceName>().is_err(),
      "a name no build has is refused when parsed"
    );

    Ok(())
  }

  #[test]
  fn a_card_naming_a_device_no_build_has_still_reads_back_byte_for_byte() -> Result<(), Box<dyn std::error::Error>> {
    let card = r#"{"device":"cpu"}"#;
    let exec: Exec = serde_json::from_str(card)?;

    assert_eq!(exec.device.as_str(), "cpu");
    assert!(
      exec.requested_device().is_err(),
      "the name fails only when it is resolved"
    );

    let written = serde_json::to_value(&exec)?;

    assert_eq!(written["device"], "cpu", "written as it was read");

    Ok(())
  }

  #[test]
  fn every_feed_mode_and_keep_is_listed_once_by_the_name_a_recipe_writes() -> Result<(), serde_json::Error> {
    assert_eq!(FeedMode::NAMES, ["auto", "resident", "stream"]);
    assert_eq!(Keep::NAMES, ["best", "last", "all"]);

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
