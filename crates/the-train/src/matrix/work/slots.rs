//! How many runs a worker trains at once: the options' count or the recipe's `slots`, and for `auto` the count raised
//! once, by the reading taken after the first run this worker trained.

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

/// One reading taken after a run: what the device's allocator reserves then, the part of it the run added, and the
/// most host bytes a run's feed held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Measured {
  /// Reserved now, the run's pages still among them.
  reserved: u64,
  /// Reserved beyond what the worker's allocator held at the start.
  pub(super) peak: u64,
  /// The most host bytes one run's feed held.
  host: u64,
}

impl Measured {
  /// A reading of `reserved` bytes, `peak` of them the run's, and `host` bytes on the host.
  #[cfg(test)]
  pub(super) const fn new(reserved: u64, peak: u64, host: u64) -> Self {
    Self { reserved, peak, host }
  }
}

// A GPU states its capacity, but no backend of the pinned Burn reports what the device has free (its allocator reading
// holds only what this process uses and reserves), so the report says nothing free and the rule falls back to the
// device's capacity less what is held and the reserve.
/// What a worker sizes its slots by: the rule, the device's memory and whether it is the host's, what its allocator
/// held at the start, and how a later reading is taken.
///
/// # Examples
///
/// The `#[cfg(test)]` tests beside this file show the rule: `auto_starts_at_one_and_is_raised_once_by_the_first_peak`
/// and `a_fixed_count_is_never_raised_and_flex_is_never_measured`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Sizing {
  /// The count, or `auto`.
  rule: Slots,
  /// The device's memory, where its backend reports it.
  memory_bytes: Option<u64>,
  /// Whether the device works in the host's memory.
  unified: bool,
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
    let identity = compute.identity();

    Self {
      rule,
      memory_bytes: identity.memory_bytes,
      unified: identity.unified_memory,
      start_reserved: reserved_now(compute).unwrap_or(0),
      read: reserved_now,
    }
  }

  /// A sizing of `rule` on a device of `memory_bytes`, its own memory, that held `start_reserved` at the start and
  /// reports `read`.
  #[cfg(all(test, feature = "testing"))]
  pub(super) const fn faked(rule: Slots, memory_bytes: Option<u64>, start_reserved: u64, read: ReadReserved) -> Self {
    Self {
      rule,
      memory_bytes,
      unified: false,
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

  /// The reading after a run, taken now before any cleanup gives its pages back, with `host` bytes its feed held;
  /// `None` when the device does not report what it reserves.
  pub(super) fn measure(&self, compute: &Compute, host: u64) -> Option<Measured> {
    (self.read)(compute).map(|reserved| Measured {
      reserved,
      peak: reserved.saturating_sub(self.start_reserved),
      host,
    })
  }

  /// The slots to add to `running` once a run was `measured`: the new indices, empty when the device holds no more.
  /// Never past [`crate::recipe::MAX_AUTO_SLOTS`].
  pub(super) fn raise(&self, running: usize, measured: Measured) -> Range<usize> {
    running..self.count(Some(measured)).max(running)
  }

  /// The count the rule gives once a run was `measured` (or not): [`Slots::count`] of the device's report.
  fn count(&self, measured: Option<Measured>) -> usize {
    let report = match measured {
      Some(Measured { reserved, peak, host }) => {
        SlotReport::new(self.memory_bytes, reserved, Some(peak)).with_host(host, self.unified)
      }
      None => SlotReport::new(self.memory_bytes, self.start_reserved, None),
    };

    self.rule.count(&report) as usize
  }
}

impl Worker<'_> {
  /// The slots to start after a run this slot just ended, read before its allocator is cleaned up: with `auto`, the
  /// first run this worker trained to its record is measured, once, and the slots its reading leaves room for are
  /// returned (the arenas' bound raised with them); every other end returns none.
  ///
  /// The reading is taken once the run's whole attempt has ended: its training, its held-out embed on the device and,
  /// when uploads overlap, the next run's program and arena built early. Its peak counts all of those, so it is never
  /// below what the run alone held.
  pub(super) fn measured(&self, ended: &Ended) -> Range<usize> {
    let trained = matches!(ended, Ended::Finished(trained) if trained.fresh);

    if !trained || !self.sizing.measures() || self.shared().peak.is_some() {
      return 0..0;
    }

    // Read off the lock: the device's answer never holds up another slot's pick.
    let Some(measured) = self.sizing.measure(self.compute, self.arenas.host_peak()) else {
      return 0..0;
    };
    let mut shared = self.shared();

    if shared.ended || shared.peak.is_some() {
      return 0..0;
    }

    let added = self.sizing.raise(shared.slots, measured);
    let peak = measured.peak;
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
  use super::{Measured, ReadReserved, Sizing};
  use crate::recipe::{MAX_AUTO_SLOTS, SLOT_RESERVE_BYTES, Slots};

  /// A gibibyte.
  const GIB: u64 = 1 << 30;

  /// A sizing on a device of its own memory that never reads the device: what these tests check is the rule alone.
  fn sizing(rule: Slots, memory: Option<u64>, start: u64) -> Sizing {
    const NEVER: ReadReserved = |_| None;

    Sizing {
      rule,
      memory_bytes: memory,
      unified: false,
      start_reserved: start,
      read: NEVER,
    }
  }

  /// A reading of a run of `peak` bytes on top of what the worker held at `start`, with no host bytes.
  const fn after(start: u64, peak: u64) -> Measured {
    Measured::new(start + peak, peak, 0)
  }

  #[test]
  fn auto_starts_at_one_and_is_raised_once_by_the_first_peak() {
    // 13 GiB beyond the reserve, 1 GiB held at the start: a 3 GiB run leaves 9 GiB, whose 90% holds two runs of
    // 3.75 GiB.
    let gpu = sizing(Slots::Auto, Some(SLOT_RESERVE_BYTES + 13 * GIB), GIB);

    assert_eq!(gpu.first(), 1, "no peak is known at the start");
    assert!(gpu.measures());
    assert_eq!(gpu.raise(1, after(GIB, 3 * GIB)), 1..3, "the measured run and two more");
    assert_eq!(
      gpu.raise(1, after(GIB, 1)),
      1..MAX_AUTO_SLOTS as usize,
      "never past the bound"
    );
    assert_eq!(
      gpu.raise(1, after(GIB, 20 * GIB)),
      1..1,
      "a run larger than the device adds none"
    );
    assert_eq!(gpu.raise(4, after(GIB, 3 * GIB)), 4..4, "never lowered");
  }

  #[test]
  fn a_unified_device_counts_the_runs_host_bytes() {
    let own = sizing(Slots::Auto, Some(SLOT_RESERVE_BYTES + 13 * GIB), GIB);
    let unified = Sizing { unified: true, ..own };
    let reading = Measured::new(4 * GIB, 3 * GIB, 2 * GIB);

    assert_eq!(
      own.raise(1, reading),
      1..3,
      "host bytes on the host's own memory: two more of 3.75 GiB in 8.1 GiB"
    );
    assert_eq!(
      unified.raise(1, reading),
      1..2,
      "on unified memory: one more of 6.25 GiB in 6.3 GiB"
    );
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
