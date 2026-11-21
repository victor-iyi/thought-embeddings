//! Tests of how a unit's progress is credited to the build's bar.

use std::sync::atomic::AtomicU64;

use super::credit;

#[test]
fn a_unit_with_no_native_stage_is_credited_its_bytes_once_when_its_lowering_reports_them_and_the_unit_ends() {
  let consumed = AtomicU64::new(0);

  // The lowering reads the unit's whole source (an adapter reports as it goes), then the unit is closed out.
  let reported = [10, 40, 100].map(|bytes| credit(&consumed, bytes));
  let closing = credit(&consumed, 100);

  assert_eq!(
    reported.iter().sum::<u64>() + closing,
    100,
    "the bar gains the unit's length, no more"
  );
  assert_eq!(closing, 0, "nothing is left to credit at the end");
}

#[test]
fn bytes_a_stage_never_reported_are_credited_when_the_unit_ends() {
  let consumed = AtomicU64::new(0);

  assert_eq!(credit(&consumed, 30), 30);
  assert_eq!(credit(&consumed, 100), 70);
}

#[test]
fn a_report_that_arrives_late_or_twice_adds_nothing() {
  let consumed = AtomicU64::new(0);

  assert_eq!(credit(&consumed, 60), 60);
  assert_eq!(credit(&consumed, 20), 0, "a smaller position than one already credited");
  assert_eq!(credit(&consumed, 60), 0);
}
