//! The numerics epoch matches the locked Burn and CubeCL minor versions, and `sum_all` equals `sum` on Flex.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::path::PathBuf;

use burn::tensor::{Device, Int, Tensor, TensorData};
use the_compute::NUMERICS_EPOCH;
use the_compute::numerics::{BURN_VERSION, CUBECL_VERSION};
use the_compute::ops::{rows_index, sum_all};

/// Every version of the registry package `name` in the workspace's `Cargo.lock`.
fn locked_versions(name: &str) -> Vec<String> {
  let lock = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.lock");
  let text = std::fs::read_to_string(&lock).expect("the workspace has a Cargo.lock");
  let wanted = format!("name = \"{name}\"");

  text
    .split("[[package]]")
    .filter(|block| block.lines().any(|line| line.trim() == wanted))
    .filter_map(|block| {
      let line = block.lines().find(|line| line.trim_start().starts_with("version = "))?;

      Some(
        line
          .trim()
          .trim_start_matches("version = ")
          .trim_matches('"')
          .to_owned(),
      )
    })
    .collect()
}

/// The one locked version of `name`; fails if the lock holds none or several.
fn locked(name: &str) -> String {
  let mut versions = locked_versions(name);
  assert_eq!(versions.len(), 1, "the lock holds exactly one `{name}`: {versions:?}");

  versions.remove(0)
}

/// `major.minor` of a semantic version.
fn minor(version: &str) -> &str {
  let mut dots = version.match_indices('.');
  dots.next();

  dots.next().map_or(version, |(at, _)| &version[..at])
}

#[test]
fn the_epoch_matches_the_locked_burn_and_cubecl_minor_versions() {
  let want = format!("burn-{}+cubecl-{}", minor(&locked("burn")), minor(&locked("cubecl")));

  assert_eq!(
    NUMERICS_EPOCH, want,
    "Burn or CubeCL moved to another minor version: bump `NUMERICS_EPOCH` by hand"
  );
}

#[test]
fn the_fingerprinted_versions_are_the_locked_ones() {
  assert_eq!(
    BURN_VERSION,
    locked("burn"),
    "update `numerics::BURN_VERSION` to the locked burn"
  );
  assert_eq!(
    CUBECL_VERSION,
    locked("cubecl"),
    "update `numerics::CUBECL_VERSION` to the locked cubecl"
  );
}

#[test]
fn minor_keeps_the_first_two_parts() {
  assert_eq!(minor("0.22.1"), "0.22");
  assert_eq!(minor("1.0.0-pre.2"), "1.0");
  assert_eq!(minor("3"), "3");
}

#[test]
fn sum_all_equals_sum_on_flex() {
  let device = Device::flex();
  let values: Vec<f32> = (0..60)
    .map(|i| f32::from(i16::try_from(i).expect("small")) * 0.25 - 3.0)
    .collect();
  let x = Tensor::<3>::from_data(TensorData::new(values, [3, 4, 5]), &device);

  #[expect(
    clippy::disallowed_methods,
    reason = "the full sum is what `sum_all` replaces; this test compares the two"
  )]
  let full: Vec<f32> = x.clone().sum().into_data().try_to_vec().expect("f32 data");
  let ours: Vec<f32> = sum_all(x).into_data().try_to_vec().expect("f32 data");

  // Sixty multiples of a quarter between -3 and 11.75: every partial sum is exact in f32, so any order agrees.
  assert_eq!(ours, full);
  assert_eq!(ours, [262.5]);
}

#[test]
fn rows_index_pads_each_row_past_its_length() {
  let device = Device::flex();
  let start = Tensor::<1, Int>::from_ints([0, 4, 9], &device);
  let len = Tensor::<1, Int>::from_ints([4, 0, 2], &device);

  let (index, real) = rows_index(start, len, 4, 100, 7);

  assert_eq!(index.dims(), [3, 4]);
  let index: Vec<i64> = index.into_data().convert::<i64>().try_to_vec().expect("i64 data");
  assert_eq!(index, [100, 101, 102, 103, 7, 7, 7, 7, 109, 110, 7, 7]);

  let real: Vec<bool> = real.into_data().try_to_vec().expect("bool data");
  let want = [
    true, true, true, true, false, false, false, false, true, true, false, false,
  ];
  assert_eq!(real, want);
}
