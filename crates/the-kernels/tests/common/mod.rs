//! Helpers the kernel test binaries share: seeded values and a tolerance comparison.

#![allow(
  dead_code,
  reason = "each test binary uses a subset, so `expect` cannot hold in all of them"
)]

use the_store::counter::draw;

/// `len` values in `[-1, 1)`, a pure function of `seed`.
pub(crate) fn values(seed: u64, len: usize) -> Vec<f64> {
  (0..len as u64)
    .map(|index| unit_draw(seed, index) * 2.0 - 1.0)
    .collect()
}

/// A draw in `[0, 1)` from the top 53 bits.
#[expect(clippy::cast_precision_loss, reason = "53 bits convert to f64 exactly")]
pub(crate) fn unit_draw(seed: u64, index: u64) -> f64 {
  (draw(seed, 0, index) >> 11) as f64 / (1_u64 << 53) as f64
}

/// Asserts that each value is within `tolerance` of the expected one, absolutely or relative to it.
pub(crate) fn assert_close(got: &[f64], want: &[f64], tolerance: f64) {
  assert_eq!(got.len(), want.len(), "lengths: got {got:?}, want {want:?}");

  for (index, (g, w)) in got.iter().zip(want).enumerate() {
    let error = (g - w).abs();

    assert!(
      error <= tolerance * w.abs().max(1.0),
      "[{index}]: got {g}, want {w}, error {error:e} over {tolerance:e}"
    );
  }
}
