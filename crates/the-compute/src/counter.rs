//! The counter-based random functions the models use: `draw`, the store's one 64-bit draw, and `lowbias32`, a 32-bit
//! mix for the elements of a mask.
//!
//! Everything random after a module is built is a pure function of integers a checkpoint already holds, so there is
//! no generator state to save and no order of evaluation to keep.

pub use the_store::counter::draw;

/// The stream numbers of [`draw`]: one per use, so two uses under one seed never share values.
pub mod stream {
  /// Initial weights.
  pub const INIT: u64 = 1;
  /// The batch sampler.
  pub const SAMPLER: u64 = 2;
  /// Dropout masks.
  pub const DROPOUT: u64 = 3;
  /// The seed of each dropout site, drawn from the run's seed.
  pub const DROPOUT_SITE: u64 = 4;
}

// Chris Wellons' `lowbias32` (hash-prospector): two multiply-xorshift rounds whose constants were searched for the
// lowest measured bias. Each output bit depends on every input bit, and it is a bijection on u32.
/// A stateless 32-bit mix used per element of a mask.
///
/// # Examples
///
/// ```
/// use the_compute::counter::lowbias32;
///
/// assert_eq!(lowbias32(0), 0, "zero is its own image");
/// assert_ne!(lowbias32(1), lowbias32(2));
/// ```
#[must_use]
pub const fn lowbias32(mut x: u32) -> u32 {
  x ^= x >> 16;
  x = x.wrapping_mul(0x7feb_352d);
  x ^= x >> 15;
  x = x.wrapping_mul(0x846c_a68b);

  x ^ (x >> 16)
}
