//! How many runs a worker trains at once: the options' count or the recipe's `slots`, and for `auto` the count raised
//! once the first run trained on the device has shown its peak.

use std::ops::Range;

use the_compute::Compute;

use super::Worker;
use super::tail::Ended;
use crate::recipe::{SlotReport, Slots};

/// Reads the bytes the device's allocator reserves now; `None` on a backend that does not report it.
type ReadReserved = fn(&Compute) -> Option<u64>;

/// The device's reserved bytes, as [`the_compute::measure::memory`] reports them.
fn reserved_now(compute: &Compute) -> Option<u64> {
  the_compute::measure::memory(compute).map(|memory| memory.reserved)
}

/// What a worker sizes its slots by: the rule, the device's memory, what its allocator held at the start, and how a
/// later reading is taken.
///
/// # Examples
///
/// The `#[cfg(test)]` tests beside this file show the rule: `auto_starts_at_one_and_is_raised_once_by_the_first_peak`
/// and `a_fixed_count_is_never_raised`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sizing {
  /// The count, or `auto`.
  rule: Slots,
  /// The device's memory, where its backend reports it.
  memory_bytes: Option<u64>,
  /// What the device's allocator reserved when the worker started.
  start_reserved: u64,
  /// Reads what it reserves later, after a run.
  read: ReadReserved,
}

impl Sizing {
  /// The sizing of a worker on `compute`: `slots` runs when above 0, else the recipe's `rule`.
  pub(super) fn new(slots: usize, rule: Slots, compute: &Compute) -> Self {
    let rule = if slots > 0 {
      Slots::Fixed(u32::try_from(slots).unwrap_or(u32::MAX))
    } else {
      rule
    };

    Self {
      rule,
      memory_bytes: compute.identity().memory_bytes,
      start_reserved: reserved_now(compute).unwrap_or(0),
      read: reserved_now,
    }
  }

  /// A sizing of `rule` on a device of `memory_bytes` that held `start_reserved` at the start and reports `read`.
  #[cfg(all(test, feature = "testing"))]
  pub(super) const fn faked(rule: Slots, memory_bytes: Option<u64>, start_reserved: u64, read: ReadReserved) -> Self {
    Self {
      rule,
      memory_bytes,
      start_reserved,
      read,
    }
  }

  /// The slots the worker starts with: a count as written, and 1 for `auto`, which knows no run's peak yet.
  pub(super) fn first(&self) -> usize {
    self.count(None)
  }

  /// Whether a trained run should be measured: `auto` on a device that reports its memory.
  pub(super) const fn measures(&self) -> bool {
    matches!(self.rule, Slots::Auto) && self.memory_bytes.is_some()
  }

  /// The run's peak, read now: what the allocator reserves beyond what it held at the start, before any cleanup gives
  /// it back; `None` when the device does not report it.
  pub(super) fn peak(&self, compute: &Compute) -> Option<u64> {
    (self.read)(compute).map(|reserved| reserved.saturating_sub(self.start_reserved))
  }

  /// The slots to add to `running` once a run's `peak` is known: the new indices, empty when the device holds no
  /// more. Never past [`crate::recipe::MAX_AUTO_SLOTS`].
  pub(super) fn raise(&self, running: usize, peak: u64) -> Range<usize> {
    running..self.count(Some(peak)).max(running)
  }

  /// The count the rule gives once `peak` is known (or not).
  fn count(&self, peak: Option<u64>) -> usize {
    let report = SlotReport::new(self.memory_bytes, self.start_reserved, peak);

    self.rule.count(&report) as usize
  }
}

impl Worker<'_> {
  /// The slots to start after a run this slot just ended, read before its allocator is cleaned up: with `auto`, the
  /// first run this worker trained to its record is measured, once, and the slots its peak leaves room for are
  /// returned (the arenas' bound raised with them); every other end returns none.
  pub(super) fn measured(&self, ended: &Ended) -> Range<usize> {
    let trained = matches!(ended, Ended::Finished(trained) if trained.fresh);

    if !trained || !self.sizing.measures() || self.shared().peak.is_some() {
      return 0..0;
    }

    // Read off the lock: the device's answer never holds up another slot's pick.
    let Some(peak) = self.sizing.peak(self.compute) else {
      return 0..0;
    };
    let mut shared = self.shared();

    if shared.ended || shared.peak.is_some() {
      return 0..0;
    }

    let added = self.sizing.raise(shared.slots, peak);
    shared.peak = Some(peak);
    shared.slots = added.end;
    drop(shared);

    if !added.is_empty() {
      self.arenas.raise(added.end);
      tracing::info!(
        peak,
        from = added.start,
        to = added.end,
        "slots raised to what the device holds"
      );
    }

    added
  }
}

#[cfg(test)]
mod tests {
  use super::{ReadReserved, Sizing};
  use crate::recipe::{MAX_AUTO_SLOTS, Slots};

  /// A sizing that never reads the device: what these tests check is the rule alone.
  fn sizing(rule: Slots, memory: Option<u64>, start: u64) -> Sizing {
    const NEVER: ReadReserved = |_| None;

    Sizing {
      rule,
      memory_bytes: memory,
      start_reserved: start,
      read: NEVER,
    }
  }

  #[test]
  fn auto_starts_at_one_and_is_raised_once_by_the_first_peak() {
    let gpu = sizing(Slots::Auto, Some(10 << 30), 1 << 30);

    assert_eq!(gpu.first(), 1, "no peak is known at the start");
    assert!(gpu.measures());
    assert_eq!(gpu.raise(1, 3 << 30), 1..2, "90% of 9 GiB holds two 3 GiB runs");
    assert_eq!(gpu.raise(1, 1), 1..MAX_AUTO_SLOTS as usize, "never past the bound");
    assert_eq!(gpu.raise(1, 20 << 30), 1..1, "a run larger than the device adds none");
    assert_eq!(gpu.raise(4, 3 << 30), 4..4, "never lowered");
  }

  #[test]
  fn a_fixed_count_is_never_raised_and_flex_is_never_measured() {
    let fixed = sizing(Slots::Fixed(3), Some(80 << 30), 0);
    let flex = sizing(Slots::Auto, None, 0);

    assert_eq!(fixed.first(), 3);
    assert!(!fixed.measures(), "a count is kept as written");
    assert_eq!(flex.first(), 1);
    assert!(!flex.measures(), "a device that reports no memory trains one run");
    assert_eq!(sizing(Slots::Fixed(0), None, 0).first(), 1, "0 means 1");
  }
}
