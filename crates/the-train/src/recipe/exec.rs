//! The two plain tables of a recipe: `[budget]`, which is keyed, and `[exec]`, how a run executes, which never is;
//! and the rule `slots = "auto"` sizes a device's runs by.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use the_compute::{Autotune, Backend, ComputeError, DeviceSpec};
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

// Fragmentation and the allocator's pool rounding take a share of a device's memory that no run's peak counts, so
// the slots fill at most this share of what is free and leave the rest as headroom.
/// The percentage of a device's free memory `slots = "auto"` may fill with runs.
///
/// # Examples
///
/// ```
/// use the_train::recipe::{SLOT_MEMORY_PERCENT, SlotReport, Slots};
///
/// // Five runs' peaks are free, but only the share the constant allows is filled.
/// let report = SlotReport::new(Some(5 * 1024), 0, Some(1024));
///
/// assert_eq!(u64::from(Slots::Auto.count(&report)), 5 * SLOT_MEMORY_PERCENT / 100);
/// ```
pub const SLOT_MEMORY_PERCENT: u64 = 90;

// Each slot is a thread with its own arena and feed pool; past a handful the host's cores, not the device, bound the
// step rate, so more slots only add memory pressure.
/// The most runs `slots = "auto"` trains on one device at once.
///
/// # Examples
///
/// ```
/// use the_train::recipe::{MAX_AUTO_SLOTS, SlotReport, Slots};
///
/// // A device a thousand peaks large still trains no more than the bound.
/// let report = SlotReport::new(Some(1000 * 1024), 0, Some(1024));
///
/// assert_eq!(Slots::Auto.count(&report), MAX_AUTO_SLOTS);
/// ```
pub const MAX_AUTO_SLOTS: u32 = 8;

/// How many runs a device trains at once: a fixed count, or `auto`, sized from the device's memory.
///
/// `auto` is `floor(free * SLOT_MEMORY_PERCENT / 100 / peak)`, at least 1 and at most [`MAX_AUTO_SLOTS`], where `free`
/// is the device's memory less what its allocator holds and `peak` is a run's measured peak. A device that reports no
/// memory (Flex) or a worker that has measured no peak yet trains one run at a time. A recipe writes `"auto"` or a
/// count; a count of 0 means 1. `[exec]` is never part of a key, so the choice moves no run key.
///
/// # Examples
///
/// ```
/// use the_train::recipe::{SlotReport, Slots};
///
/// let gpu = SlotReport::new(Some(80 << 30), 2 << 30, Some(16 << 30));
/// let flex = SlotReport::new(None, 0, Some(16 << 30));
///
/// assert_eq!(Slots::default(), Slots::Auto);
/// assert_eq!(Slots::Auto.count(&gpu), 4, "90% of 78 GiB holds four 16 GiB runs");
/// assert_eq!(Slots::Auto.count(&flex), 1, "a device that reports no memory trains one run");
/// assert_eq!(Slots::Fixed(2).count(&flex), 2, "a count is kept as written");
/// assert_eq!(serde_json::to_string(&Slots::Auto)?, r#""auto""#);
/// assert_eq!(serde_json::from_str::<Slots>("3")?, Slots::Fixed(3));
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Slots {
  /// As many as the device's free memory holds at a run's measured peak, within [`MAX_AUTO_SLOTS`].
  #[default]
  Auto,
  /// This many, 0 read as 1.
  Fixed(u32),
}

impl Slots {
  /// The runs to train at once on the device `report` describes; the same report always gives the same count.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::{SlotReport, Slots};
  ///
  /// let unmeasured = SlotReport::new(Some(80 << 30), 0, None);
  ///
  /// assert_eq!(Slots::Auto.count(&unmeasured), 1, "no peak measured yet: one run");
  /// assert_eq!(Slots::Fixed(0).count(&unmeasured), 1, "0 means 1");
  /// ```
  #[must_use]
  pub fn count(self, report: &SlotReport) -> u32 {
    match self {
      Self::Fixed(count) => count.max(1),
      Self::Auto => report.fits(),
    }
  }
}

impl Serialize for Slots {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    match self {
      Self::Auto => serializer.serialize_str("auto"),
      Self::Fixed(count) => serializer.serialize_u32(*count),
    }
  }
}

impl<'de> Deserialize<'de> for Slots {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    deserializer.deserialize_any(SlotsVisitor)
  }
}

/// Reads the two spellings a recipe or a card holds: a count, or `"auto"`.
struct SlotsVisitor;

impl serde::de::Visitor<'_> for SlotsVisitor {
  type Value = Slots;

  fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.write_str("a count of runs or \"auto\"")
  }

  fn visit_u64<E: serde::de::Error>(self, count: u64) -> Result<Slots, E> {
    u32::try_from(count)
      .map(Slots::Fixed)
      .map_err(|_| E::invalid_value(serde::de::Unexpected::Unsigned(count), &self))
  }

  fn visit_i64<E: serde::de::Error>(self, count: i64) -> Result<Slots, E> {
    u32::try_from(count)
      .map(Slots::Fixed)
      .map_err(|_| E::invalid_value(serde::de::Unexpected::Signed(count), &self))
  }

  fn visit_str<E: serde::de::Error>(self, name: &str) -> Result<Slots, E> {
    match name {
      "auto" => Ok(Slots::Auto),
      _ => Err(E::invalid_value(serde::de::Unexpected::Str(name), &self)),
    }
  }
}

/// What a device reports for sizing its slots: its memory, what its allocator holds, and a run's measured peak.
///
/// # Examples
///
/// ```
/// use the_train::recipe::SlotReport;
///
/// let report = SlotReport::new(Some(24 << 30), 4 << 30, Some(5 << 30));
///
/// assert_eq!(report.free_bytes(), Some(20 << 30));
/// assert_eq!(report.fits(), 3, "90% of 20 GiB holds three 5 GiB runs");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotReport {
  /// The device's memory, where its backend reports it (`DeviceIdentity::memory_bytes`).
  pub memory_bytes: Option<u64>,
  /// What the device's allocator holds already.
  pub reserved_bytes: u64,
  /// The most one run of the plan held on the device, once a run has been measured.
  pub run_peak_bytes: Option<u64>,
}

impl SlotReport {
  /// A report of a device of `memory_bytes`, `reserved_bytes` of it held, and a run's measured peak.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::SlotReport;
  ///
  /// assert_eq!(SlotReport::new(None, 0, None).free_bytes(), None);
  /// ```
  #[must_use]
  pub const fn new(memory_bytes: Option<u64>, reserved_bytes: u64, run_peak_bytes: Option<u64>) -> Self {
    Self {
      memory_bytes,
      reserved_bytes,
      run_peak_bytes,
    }
  }

  /// The device's memory its allocator does not hold, or `None` when the device reports no memory.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::SlotReport;
  ///
  /// assert_eq!(SlotReport::new(Some(8), 10, None).free_bytes(), Some(0), "never below zero");
  /// ```
  #[must_use]
  pub const fn free_bytes(&self) -> Option<u64> {
    match self.memory_bytes {
      Some(memory) => Some(memory.saturating_sub(self.reserved_bytes)),
      None => None,
    }
  }

  /// The runs that fit: `floor(free * SLOT_MEMORY_PERCENT / 100 / peak)` within 1 and [`MAX_AUTO_SLOTS`], or 1
  /// when the memory or the peak is unknown.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::SlotReport;
  ///
  /// assert_eq!(SlotReport::new(Some(1 << 30), 0, Some(2 << 30)).fits(), 1, "a run larger than the device: one");
  /// ```
  #[must_use]
  pub fn fits(&self) -> u32 {
    let (Some(free), Some(peak)) = (self.free_bytes(), self.run_peak_bytes) else {
      return 1;
    };

    if peak == 0 {
      return 1;
    }

    let usable = u128::from(free) * u128::from(SLOT_MEMORY_PERCENT) / 100;
    let runs = usable / u128::from(peak);

    u32::try_from(runs).unwrap_or(u32::MAX).clamp(1, MAX_AUTO_SLOTS)
  }
}

#[cfg(test)]
mod tests;
