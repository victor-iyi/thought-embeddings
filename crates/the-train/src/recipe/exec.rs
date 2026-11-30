//! The two plain tables of a recipe: `[budget]`, which is keyed, and `[exec]`, how a run executes, which never is.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use the_compute::{Autotune, Backend, ComputeError, DeviceSpec};
use the_store::Closed;

use super::slots::Slots;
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

// Every backend draws the device's masks exactly (integer limbs that never wrap), so the choice is speed alone: a GPU
// draws them faster than it uploads one byte per activation per site a step, while on Flex the device is the host's
// own cores and the host build measures the faster.
/// Where the dropout masks are drawn: the same bits from either, so the choice moves no number and no key.
///
/// `auto`, the default, resolves per backend when a run starts ([`MaskSource::on`]): the device on a GPU (Metal,
/// CUDA, ROCm, Vulkan), the host on Flex. `host` and `device` are kept as written.
///
/// # Examples
///
/// ```
/// use the_compute::Backend;
/// use the_train::recipe::{Exec, MaskSource};
///
/// assert_eq!(MaskSource::default(), MaskSource::Auto);
/// assert_eq!(Exec::default().masks, MaskSource::Auto);
/// assert_eq!(MaskSource::Auto.on(Backend::Cuda), MaskSource::Device);
/// assert_eq!(MaskSource::Auto.on(Backend::Flex), MaskSource::Host);
/// assert_eq!(serde_json::from_str::<MaskSource>(r#""host""#)?, MaskSource::Host, "host stays a choice");
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum MaskSource {
  /// The device on a GPU backend, the host on Flex.
  #[default]
  Auto,
  /// On the host, uploaded with the batch.
  Host,
  /// On the device, from the rows' ids.
  Device,
}

impl MaskSource {
  /// Where the masks are drawn on `backend`: `auto` resolved, `host` and `device` as they are.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_compute::Backend;
  /// use the_train::recipe::MaskSource;
  ///
  /// for gpu in [Backend::Metal, Backend::Cuda, Backend::Rocm, Backend::Vulkan] {
  ///   assert_eq!(MaskSource::Auto.on(gpu), MaskSource::Device, "{gpu:?}");
  /// }
  ///
  /// assert_eq!(MaskSource::Auto.on(Backend::Flex), MaskSource::Host);
  /// assert_eq!(MaskSource::Device.on(Backend::Flex), MaskSource::Device, "a choice is kept");
  /// ```
  #[must_use]
  pub const fn on(self, backend: Backend) -> Self {
    match (self, backend) {
      (Self::Auto, Backend::Flex) => Self::Host,
      (Self::Auto, Backend::Metal | Backend::Cuda | Backend::Rocm | Backend::Vulkan) => Self::Device,
      (chosen @ (Self::Host | Self::Device), _) => chosen,
    }
  }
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
    masks: MaskSource = MaskSource::Auto, "\"auto\"",
      "Where dropout masks are drawn: auto (the device on a GPU, the host on Flex), device or host";
    checkpoint: Checkpoint = Checkpoint::default(), "{ secs = 600, keep = \"best\" }",
      "How often a run checkpoints, and what it keeps";
    log_every: u32 = 10, "10", "Updates between two logged lines";
    autotune: Autotune = Autotune::Minimal, "\"minimal\"", "How hard kernels are tuned: minimal or balanced";
    tier_every: u32 = 0, "0",
      "0: only stop, pause and end states reach a tier; N: also every N-th cadence state";
    slots: Slots = Slots::Auto, "\"auto\"",
      "Runs a device trains at once: a count, or auto, sized from its free memory and a run's peak";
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
mod tests;
