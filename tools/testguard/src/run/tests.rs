//! Tests of the small rules of the run.

use super::*;

#[test]
fn a_fraction_of_memory_is_clamped_to_what_there_is() {
  assert_eq!(fraction_of(1000, 0.5), 500);
  assert_eq!(fraction_of(1000, 7.0), 1000);
  assert_eq!(fraction_of(1000, -1.0), 0);
}

#[test]
fn every_core_is_used_and_every_binary_gets_two_threads_where_there_are_cores_for_them() {
  // (cores, binaries at once, threads each)
  for (cores, running, threads) in [
    (1, 1, 1),
    (2, 1, 2),
    (3, 2, 2),
    (4, 2, 2),
    (6, 3, 2),
    (10, 5, 2),
    (64, 32, 2),
  ] {
    assert_eq!(plan_threads(cores), (running, threads), "{cores} cores");
  }

  assert_eq!(plan_threads(0), (1, 1), "an unknown core count is one core");
}
