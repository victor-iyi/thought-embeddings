//! The rule `slots = "auto"` sizes a device's runs by: what the device has free, a measured run's peak with headroom,
//! and on unified memory the host bytes a run holds beside it.

use std::fmt;

use serde::{Deserialize, Deserializer, Serialize, Serializer};

// Fragmentation and the allocator's pool rounding take a share of a device's memory that no run's peak counts, so
// the slots fill at most this share of what is free and leave the rest as headroom.
/// The percentage of a device's free memory `slots = "auto"` may fill with runs.
///
/// # Examples
///
/// ```
/// use the_train::recipe::{SlotReport, Slots};
///
/// // 5 GiB free and a run of 1 GiB: 90% of it, 4.5 GiB, holds three more runs at their 1.25 GiB cost.
/// let report = SlotReport::new(Some(1 << 40), 0, Some(1 << 30)).with_reported_free(Some(5 << 30));
///
/// assert_eq!(Slots::Auto.count(&report), 4, "the measured run and three more");
/// ```
pub const SLOT_MEMORY_PERCENT: u64 = 90;

// One run's peak is one sample: another fold of the plan, a longer sentence or a step the run never reached can hold
// more, so each slot added is costed at its peak and this share again.
/// The share of a measured run's peak `slots = "auto"` adds to it as the cost of each slot it adds, in percent.
///
/// # Examples
///
/// ```
/// use the_train::recipe::{SlotReport, Slots};
///
/// // Room for exactly two more runs at their bare peak, but not at their peak and its headroom.
/// let tight = SlotReport::new(Some(1 << 40), 0, Some(10 << 30)).with_reported_free(Some(23 << 30));
///
/// assert_eq!(Slots::Auto.count(&tight), 2, "one more, not two");
/// ```
pub const RUN_PEAK_HEADROOM_PERCENT: u64 = 25;

// A device that does not say what is free shows only its total and this process's allocator: the display, the
// driver's contexts and other processes hold memory neither reading sees, so that much is never counted as free.
/// Bytes of a device's memory `slots = "auto"` leaves out when the device does not report what is free.
///
/// # Examples
///
/// ```
/// use the_train::recipe::{SLOT_RESERVE_BYTES, SlotReport};
///
/// let report = SlotReport::new(Some(SLOT_RESERVE_BYTES + 1024), 0, None);
///
/// assert_eq!(report.free_bytes(), Some(1024));
/// ```
pub const SLOT_RESERVE_BYTES: u64 = 2 << 30;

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
/// let report = SlotReport::new(Some(1 << 50), 0, Some(1024));
///
/// assert_eq!(Slots::Auto.count(&report), MAX_AUTO_SLOTS);
/// ```
pub const MAX_AUTO_SLOTS: u32 = 8;

/// How many runs a device trains at once: a fixed count, or `auto`, sized from the device's memory.
///
/// `auto` starts at one run. Once a run has been measured, it is `1 + floor(free * SLOT_MEMORY_PERCENT / 100 /
/// cost)`, at most [`MAX_AUTO_SLOTS`] ([`SlotReport::fits`]): `free` is what the device reports as free, or, when it
/// reports nothing, its memory less what its allocator reserves now (the measured run's pages among them), less
/// [`SLOT_RESERVE_BYTES`], and on unified memory less the measured run's host bytes; `cost` is the run's peak, plus its
/// host bytes on unified memory, plus [`RUN_PEAK_HEADROOM_PERCENT`] of that. A device that reports no memory (Flex)
/// trains one run. A recipe writes `"auto"` or a count; a count of 0 means 1. `[exec]` is never part of a key, so the
/// choice moves no run key.
///
/// # Examples
///
/// ```
/// use the_train::recipe::{SlotReport, Slots};
///
/// // 80 GiB, 2 GiB held at the start and a measured run of 16 GiB still reserved: 60 GiB free, 20 GiB a run.
/// let gpu = SlotReport::new(Some(80 << 30), 18 << 30, Some(16 << 30));
/// let flex = SlotReport::new(None, 0, Some(16 << 30));
///
/// assert_eq!(Slots::default(), Slots::Auto);
/// assert_eq!(Slots::Auto.count(&gpu), 3, "the measured run and two more");
/// assert_eq!(Slots::Auto.count(&flex), 1, "a device that reports no memory trains one run");
/// assert_eq!(Slots::Fixed(2).count(&flex), 2, "a count is kept as written");
/// assert_eq!(serde_json::to_string(&Slots::Auto)?, r#""auto""#);
/// assert_eq!(serde_json::from_str::<Slots>("3")?, Slots::Fixed(3));
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Slots {
  /// As many as the device's free memory holds at a run's measured peak and its headroom, within
  /// [`MAX_AUTO_SLOTS`].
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

/// What a device reports for sizing its slots: its memory, what it says is free, what its allocator holds now, a
/// measured run's peak, and the host bytes a run holds beside it.
///
/// # Examples
///
/// ```
/// use the_train::recipe::{SLOT_RESERVE_BYTES, SlotReport};
///
/// let report = SlotReport::new(Some(24 << 30), 4 << 30, Some(3 << 30));
///
/// assert_eq!(report.free_bytes(), Some((20 << 30) - SLOT_RESERVE_BYTES));
/// assert_eq!(report.fits(), 5, "the measured run and four more of 3.75 GiB in 90% of 18 GiB");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotReport {
  /// The device's memory, where its backend reports it (`DeviceIdentity::memory_bytes`).
  pub memory_bytes: Option<u64>,
  /// What the device reports as free, where its backend does: what other processes and workers hold is out of it.
  pub reported_free_bytes: Option<u64>,
  /// What this process's allocator holds on the device now: once a run was measured, its pages are among them.
  pub reserved_bytes: u64,
  /// The most one run of the plan held on the device, once a run has been measured.
  pub run_peak_bytes: Option<u64>,
  /// The most one run held on the host (its feed's ring and one-off buffers).
  pub run_host_bytes: u64,
  /// Whether the device works in the host's memory, so a run's host bytes come out of the same memory.
  pub unified_memory: bool,
}

impl SlotReport {
  /// A report of a device of `memory_bytes` that reports nothing free, `reserved_bytes` of it held, a measured run's
  /// peak, and no host bytes.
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
      reported_free_bytes: None,
      reserved_bytes,
      run_peak_bytes,
      run_host_bytes: 0,
      unified_memory: false,
    }
  }

  /// The report with what the device says is free, which then stands in for its memory less what is reserved.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::{SlotReport, Slots};
  ///
  /// // 80 GiB, this worker holding 2 GiB, other users 72 GiB: the device has 6 GiB free.
  /// let shared = SlotReport::new(Some(80 << 30), 2 << 30, Some(1 << 30)).with_reported_free(Some(6 << 30));
  ///
  /// assert_eq!(shared.free_bytes(), Some(6 << 30));
  /// assert_eq!(Slots::Auto.count(&shared), 5, "four more runs of 1.25 GiB in 5.4 GiB");
  /// assert_eq!(Slots::Auto.count(&SlotReport::new(Some(80 << 30), 2 << 30, Some(1 << 30))), 8, "its total alone");
  /// ```
  #[must_use]
  pub const fn with_reported_free(mut self, free_bytes: Option<u64>) -> Self {
    self.reported_free_bytes = free_bytes;

    self
  }

  /// The report with `host_bytes` a run holds on the host, counted against the device when `unified_memory` holds.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::{SLOT_RESERVE_BYTES, SlotReport, Slots};
  ///
  /// let device = SlotReport::new(Some(SLOT_RESERVE_BYTES + (11 << 30)), 1 << 30, Some(1 << 30));
  ///
  /// assert_eq!(Slots::Auto.count(&device), 8, "the measured run and seven more of 1.25 GiB in 90% of 10 GiB");
  /// assert_eq!(Slots::Auto.count(&device.with_host(3 << 30, false)), 8, "host bytes on their own memory");
  /// assert_eq!(Slots::Auto.count(&device.with_host(3 << 30, true)), 2, "5 GiB a run in 90% of 7 GiB");
  /// ```
  #[must_use]
  pub const fn with_host(mut self, host_bytes: u64, unified_memory: bool) -> Self {
    self.run_host_bytes = host_bytes;
    self.unified_memory = unified_memory;

    self
  }

  /// The memory more runs may take: what the device reports as free, else its memory less what its allocator holds,
  /// less [`SLOT_RESERVE_BYTES`] and, on unified memory, less a run's host bytes; `None` when the device reports
  /// neither.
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
    if let Some(free) = self.reported_free_bytes {
      return Some(free);
    }

    let Some(memory) = self.memory_bytes else {
      return None;
    };

    let held = if self.unified_memory {
      self.reserved_bytes.saturating_add(self.run_host_bytes)
    } else {
      self.reserved_bytes
    };

    Some(memory.saturating_sub(held).saturating_sub(SLOT_RESERVE_BYTES))
  }

  /// What each slot added is costed at: a run's peak, its host bytes on unified memory, and
  /// [`RUN_PEAK_HEADROOM_PERCENT`] of both; `None` before a run is measured.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::SlotReport;
  ///
  /// assert_eq!(SlotReport::new(None, 0, Some(4 << 30)).run_cost(), Some(5 << 30));
  /// assert_eq!(SlotReport::new(None, 0, Some(4 << 30)).with_host(4 << 30, true).run_cost(), Some(10 << 30));
  /// ```
  #[must_use]
  pub fn run_cost(&self) -> Option<u128> {
    let peak = self.run_peak_bytes?;
    let host = if self.unified_memory { self.run_host_bytes } else { 0 };
    let bare = u128::from(peak) + u128::from(host);

    // Rounded up: a slot is never costed below its peak and headroom.
    Some((bare * u128::from(100 + RUN_PEAK_HEADROOM_PERCENT)).div_ceil(100))
  }

  /// The runs that fit: the measured run and `floor(free * SLOT_MEMORY_PERCENT / 100 / cost)` more, at most
  /// [`MAX_AUTO_SLOTS`]; 1 when the memory or the peak is unknown, or the peak is 0.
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
    let (Some(free), Some(cost)) = (self.free_bytes(), self.run_cost()) else {
      return 1;
    };

    if cost == 0 {
      return 1;
    }

    let usable = u128::from(free) * u128::from(SLOT_MEMORY_PERCENT) / 100;
    let more = usable / cost;

    u32::try_from(more)
      .unwrap_or(u32::MAX)
      .saturating_add(1)
      .min(MAX_AUTO_SLOTS)
  }
}

#[cfg(test)]
mod tests;
