//! `slots = "auto"` never fills more memory than the device has free at a run's peak and its headroom, follows what
//! the device reports as free over its own reading, counts a run's host bytes on unified memory, and gives one count
//! per device report.

use super::{MAX_AUTO_SLOTS, RUN_PEAK_HEADROOM_PERCENT, SLOT_MEMORY_PERCENT, SLOT_RESERVE_BYTES, SlotReport, Slots};

/// A gibibyte.
const GIB: u64 = 1 << 30;

/// Device memories from none to past the bound, reported free memory from none to all of it, what the allocator
/// holds, peaks from none to the device, and host bytes on separate and on unified memory.
fn reports() -> Vec<SlotReport> {
  let memories = [
    None,
    Some(0),
    Some(GIB),
    Some(8 * GIB),
    Some(24 * GIB),
    Some(80 * GIB),
    Some(u64::MAX),
  ];
  let reported = [None, Some(0), Some(GIB / 2), Some(6 * GIB), Some(u64::MAX)];
  let reserved = [0, GIB / 2, 3 * GIB];
  let peaks = [
    None,
    Some(0),
    Some(1),
    Some(GIB / 3),
    Some(GIB),
    Some(5 * GIB),
    Some(100 * GIB),
  ];
  let hosts = [(0, false), (2 * GIB, false), (2 * GIB, true)];

  let mut all = Vec::new();

  for memory in memories {
    for free in reported {
      for held in reserved {
        for peak in peaks {
          for (host, unified) in hosts {
            all.push(
              SlotReport::new(memory, held, peak)
                .with_reported_free(free)
                .with_host(host, unified),
            );
          }
        }
      }
    }
  }

  all
}

#[test]
fn auto_slots_never_fill_more_than_the_free_memory_allows_at_each_runs_headroom() {
  for report in reports() {
    let count = Slots::Auto.count(&report);

    assert!((1..=MAX_AUTO_SLOTS).contains(&count), "{report:?}: {count}");

    // One slot is the floor: a worker always trains. Past it, every slot added fits the usable share of what is free
    // at the run's peak, its host bytes on unified memory, and its headroom.
    if count > 1 {
      let (Some(free), Some(peak)) = (report.free_bytes(), report.run_peak_bytes) else {
        panic!("{report:?}: more than one slot without a memory and a peak");
      };
      let host = if report.unified_memory {
        report.run_host_bytes
      } else {
        0
      };
      let cost = (u128::from(peak) + u128::from(host)) * u128::from(100 + RUN_PEAK_HEADROOM_PERCENT);

      assert!(
        u128::from(count - 1) * cost <= u128::from(free) * u128::from(SLOT_MEMORY_PERCENT),
        "{report:?}: {count} slots"
      );
    }

    // What the device does not report free is its memory less what is held and the reserve, never more.
    if report.reported_free_bytes.is_none()
      && let (Some(free), Some(memory)) = (report.free_bytes(), report.memory_bytes)
    {
      assert!(
        free
          <= memory
            .saturating_sub(report.reserved_bytes)
            .saturating_sub(SLOT_RESERVE_BYTES),
        "{report:?}"
      );
    }
  }
}

#[test]
fn memory_other_users_hold_is_left_to_them() {
  // An 80 GiB device: this worker holds 2 GiB (a measured run of 1 GiB among it), other processes 72 GiB.
  let alone = SlotReport::new(Some(80 * GIB), 2 * GIB, Some(GIB));
  let shared = alone.with_reported_free(Some(6 * GIB));

  assert_eq!(
    Slots::Auto.count(&alone),
    MAX_AUTO_SLOTS,
    "its own reading alone sees the device empty"
  );
  assert_eq!(
    Slots::Auto.count(&shared),
    5,
    "what the device reports free: four more runs of 1.25 GiB in 5.4 GiB"
  );

  // Others hold all but what one run's headroom needs: no slot is added.
  let full = alone.with_reported_free(Some(GIB));

  assert_eq!(Slots::Auto.count(&full), 1, "1 GiB free holds no run of 1.25 GiB");
}

#[test]
fn one_peak_reading_adds_no_slot_its_headroom_does_not_hold() {
  // Exactly two more runs' bare peaks fit the usable share, but not their headroom.
  let peak = 10 * GIB;
  let free = (2 * peak) * 100 / SLOT_MEMORY_PERCENT + 1;
  let report = SlotReport::new(Some(1 << 50), 0, Some(peak)).with_reported_free(Some(free));

  assert_eq!(Slots::Auto.count(&report), 2, "one more, at its peak and headroom");
}

#[test]
fn a_runs_host_bytes_count_against_unified_memory_only() {
  let device = SlotReport::new(Some(SLOT_RESERVE_BYTES + 11 * GIB), GIB, Some(GIB));
  let host = 3 * GIB;

  assert_eq!(
    Slots::Auto.count(&device.with_host(host, false)),
    Slots::Auto.count(&device)
  );
  assert_eq!(
    device.with_host(host, true).free_bytes(),
    Some(7 * GIB),
    "the measured run's host bytes are out of what is free"
  );
  assert_eq!(
    Slots::Auto.count(&device.with_host(host, true)),
    2,
    "5 GiB a run in 90% of 7 GiB"
  );
}

#[test]
fn auto_slots_are_one_count_per_report_and_one_where_memory_is_not_reported() {
  let first: Vec<u32> = reports().iter().map(|report| Slots::Auto.count(report)).collect();
  let again: Vec<u32> = reports().iter().map(|report| Slots::Auto.count(report)).collect();

  assert_eq!(first, again, "the same report gives the same count");

  let flex = SlotReport::new(None, 0, Some(1));
  let unmeasured = SlotReport::new(Some(80 << 30), 0, None);

  assert_eq!(
    Slots::Auto.count(&flex),
    1,
    "a device that reports no memory, as Flex, trains one run"
  );
  assert_eq!(Slots::Auto.count(&unmeasured), 1, "no peak measured yet: one run");
  assert_eq!(Slots::Fixed(3).count(&flex), 3, "a count is kept as written");
  assert_eq!(Slots::Fixed(0).count(&flex), 1, "0 means 1");
}
