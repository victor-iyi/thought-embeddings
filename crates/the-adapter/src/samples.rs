//! Sample columns stored as little-endian floats: their precision, their conversion to the `f32` THE-IR streams hold,
//! and what that conversion rounds away.
//!
//! # Examples
//!
//! ```
//! use the_adapter::samples::{Precision, rounding_loss, to_f32_le};
//!
//! let bytes: Vec<u8> = [0.5_f64, 0.1].iter().flat_map(|v| v.to_le_bytes()).collect();
//! let mut out = Vec::new();
//! to_f32_le(&bytes, Precision::Double, &mut out);
//! assert_eq!(out, [0.5, 0.1_f32]);
//!
//! let loss = rounding_loss(&bytes);
//! assert_eq!(loss.changed, 1, "0.5 is exact in f32, 0.1 is not");
//! assert!(loss.max_abs > 0.0 && loss.max_abs < 1e-8);
//! ```

use serde::Serialize;

/// The floating class of a source's sample matrices, and so of its sample columns: `single` (`f32`) or `double`
/// (`f64`), little-endian.
///
/// # Examples
///
/// ```
/// use the_adapter::samples::Precision;
///
/// assert_eq!(Precision::Double.bytes(), 8);
/// assert_eq!(Precision::Single.class_name(), "single");
/// assert_eq!(serde_json::to_string(&Precision::Double)?, "\"double\"");
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
  /// `single`: the columns are little-endian `f32`.
  Single,
  /// `double`: the columns are little-endian `f64`.
  Double,
}

impl Precision {
  /// Bytes per sample value.
  #[must_use]
  pub const fn bytes(self) -> usize {
    match self {
      Self::Single => 4,
      Self::Double => 8,
    }
  }

  /// The MATLAB class of the sample matrices (`single`, `double`).
  #[must_use]
  pub const fn class_name(self) -> &'static str {
    match self {
      Self::Single => "single",
      Self::Double => "double",
    }
  }
}

/// Replaces `out` with the little-endian samples `bytes` of `precision` as `f32`: single bit for bit, double rounded to
/// nearest (as `as f32` rounds). Trailing bytes short of a whole sample are ignored; `out` keeps its capacity, so a
/// caller converting many runs reuses one buffer.
///
/// # Examples
///
/// ```
/// use the_adapter::samples::{Precision, to_f32_le};
///
/// let mut out = vec![9.0];
/// to_f32_le(&1.5_f32.to_le_bytes(), Precision::Single, &mut out);
/// assert_eq!(out, [1.5]);
/// ```
pub fn to_f32_le(bytes: &[u8], precision: Precision, out: &mut Vec<f32>) {
  out.clear();

  match precision {
    Precision::Single => out.extend(bytes.as_chunks::<4>().0.iter().map(|&b| f32::from_le_bytes(b))),
    #[expect(
      clippy::cast_possible_truncation,
      reason = "IR streams are f32: a double sample rounds to nearest"
    )]
    Precision::Double => out.extend(bytes.as_chunks::<8>().0.iter().map(|&b| f64::from_le_bytes(b) as f32)),
  }
}

/// What rounding a column of doubles to `f32` changes.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RoundingLoss {
  /// Values whose rounding changes them by more than zero (a NaN or an infinity never counts).
  pub changed: u64,
  /// The largest absolute change; zero when none changed.
  pub max_abs: f64,
}

/// What rounding each little-endian `f64` of `bytes` to `f32` loses: a value counts when `|v - (v as f32)| > 0`, so a
/// NaN (whose difference is NaN) and an infinity (likewise) never count. Trailing bytes short of a whole value are
/// ignored.
///
/// # Examples
///
/// ```
/// use the_adapter::samples::rounding_loss;
///
/// let bytes: Vec<u8> = [f64::NAN, f64::INFINITY, 2.0, 1e300].iter().flat_map(|v| v.to_le_bytes()).collect();
/// let loss = rounding_loss(&bytes);
/// assert_eq!(loss.changed, 1, "only 1e300, which overflows f32");
/// assert!(loss.max_abs.is_infinite());
/// ```
#[must_use]
pub fn rounding_loss(bytes: &[u8]) -> RoundingLoss {
  let mut total = RoundingLoss::default();

  for &b in bytes.as_chunks::<8>().0 {
    let value = f64::from_le_bytes(b);

    #[expect(clippy::cast_possible_truncation, reason = "the rounding the lowering does")]
    let lost = (value - f64::from(value as f32)).abs();

    if lost > 0.0 {
      total.changed += 1;
      total.max_abs = total.max_abs.max(lost);
    }
  }

  total
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn doubles_round_to_nearest_and_singles_keep_their_bits() {
    let doubles = [1.0_f64, 0.1, -0.0, f64::NAN, 3.000_000_1, 1e-50, 1e300];
    let bytes: Vec<u8> = doubles.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out = Vec::new();
    to_f32_le(&bytes, Precision::Double, &mut out);

    #[expect(clippy::cast_possible_truncation, reason = "the reference rounding")]
    let expected: Vec<u32> = doubles.iter().map(|&v| (v as f32).to_bits()).collect();

    assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), expected);

    let singles = [f32::NAN, -0.0, 7.25, f32::MIN_POSITIVE / 2.0];
    let mut bytes: Vec<u8> = singles.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes.push(0xff);
    to_f32_le(&bytes, Precision::Single, &mut out);

    assert_eq!(
      out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      singles.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
      "bit for bit, the trailing byte ignored"
    );
  }

  #[test]
  fn the_rounding_loss_counts_only_values_that_change_and_keeps_the_largest_change() {
    let values = [0.25_f64, 0.1, 1_000_000.1, f64::NAN, f64::NEG_INFINITY];
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();

    let loss = rounding_loss(&bytes);

    #[expect(clippy::cast_possible_truncation, reason = "the reference rounding")]
    let change = |v: f64| (v - f64::from(v as f32)).abs();

    assert_eq!(loss.changed, 2);
    assert_eq!(loss.max_abs, change(0.1).max(change(1_000_000.1)));
    assert_eq!(rounding_loss(&[]), RoundingLoss::default());
  }
}
