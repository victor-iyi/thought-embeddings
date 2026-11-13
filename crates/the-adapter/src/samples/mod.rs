//! Sample columns stored as little-endian floats.
//!
//! The module holds a column's [`Precision`], its conversion to the `f32` THE-IR streams hold ([`to_f32_le`] into a
//! reusable vector, [`fill_f32_le`] into a slice, [`as_f32_le`] borrowing when it can), and what that conversion
//! rounds away ([`rounding_loss`], [`rounding_loss_column`]).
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

use rayon::prelude::*;
use serde::Serialize;

// Converting a sample is a load, a rounding and a store, which one core does for hundreds of thousands of samples in
// the time it takes to wake a second thread. A run is split only when it is long enough to win that time back; a
// shorter one is converted where it is.
/// The shortest run of samples converted on more than one thread (4 MiB of `f32` out).
const PARALLEL_SAMPLES: usize = 1 << 20;

/// The fewest samples one rayon task converts when a run is split (256 KiB of `f32` out).
const TASK_SAMPLES: usize = 1 << 16;

/// How many values a rounding-loss scan folds side by side.
const LANES: usize = 8;

/// The floating class of a source's sample matrices, and so of its sample columns.
///
/// Either `single` (`f32`) or `double` (`f64`), little-endian.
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

/// Replaces `out` with the little-endian samples `bytes` of `precision`, as `f32`.
///
/// A `single` sample keeps its bits. A `double` sample is rounded to the nearest `f32` (as `as f32` rounds).
/// Trailing bytes short of a whole sample are ignored. `out` keeps its capacity, so a caller converting many runs
/// reuses one buffer.
///
/// A long run is converted on the current rayon pool, each thread writing its own part of `out` in place. Every
/// sample is converted on its own, so the result is the same for any number of threads.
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
    Precision::Single => extend(out, bytes.as_chunks::<4>().0, |&sample| f32::from_le_bytes(sample)),
    #[expect(
      clippy::cast_possible_truncation,
      reason = "IR streams are f32: a double sample rounds to nearest"
    )]
    Precision::Double => extend(out, bytes.as_chunks::<8>().0, |&sample| {
      f64::from_le_bytes(sample) as f32
    }),
  }
}

/// Appends `convert` of each of `samples` to `out`, in order.
///
/// On the current rayon pool when the run has at least [`PARALLEL_SAMPLES`], else on the calling thread.
fn extend<const N: usize>(out: &mut Vec<f32>, samples: &[[u8; N]], convert: impl Fn(&[u8; N]) -> f32 + Sync + Send) {
  if samples.len() < PARALLEL_SAMPLES {
    out.extend(samples.iter().map(convert));
  } else {
    // An indexed parallel iterator extends a vector in place: each task writes its own range of the new elements.
    out.par_extend(samples.par_iter().with_min_len(TASK_SAMPLES).map(convert));
  }
}

/// Fills `out` with the little-endian samples `bytes` of `precision`, as `f32`.
///
/// This is [`to_f32_le`] into a slice the caller owns: a `single` sample keeps its bits, a `double` sample is rounded
/// to the nearest `f32`, and trailing bytes short of a whole sample are ignored. It serves a caller that keeps one
/// large buffer and fills separate parts of it from several runs, each part on its own thread.
///
/// A long run is itself converted on the current rayon pool; the result is the same for any number of threads.
///
/// # Panics
///
/// If `out` does not have exactly one element per whole sample of `bytes`.
///
/// # Examples
///
/// ```
/// use the_adapter::samples::{Precision, fill_f32_le};
///
/// // Two runs of doubles, converted into the two halves of one buffer.
/// let first: Vec<u8> = [0.5_f64, 0.25].iter().flat_map(|v| v.to_le_bytes()).collect();
/// let second: Vec<u8> = [1.5_f64, 0.1].iter().flat_map(|v| v.to_le_bytes()).collect();
///
/// let mut out = [0.0_f32; 4];
/// let (head, tail) = out.split_at_mut(2);
/// fill_f32_le(&first, Precision::Double, head);
/// fill_f32_le(&second, Precision::Double, tail);
///
/// assert_eq!(out, [0.5, 0.25, 1.5, 0.1]);
/// ```
pub fn fill_f32_le(bytes: &[u8], precision: Precision, out: &mut [f32]) {
  match precision {
    Precision::Single => fill(out, bytes.as_chunks::<4>().0, |&sample| f32::from_le_bytes(sample)),
    #[expect(
      clippy::cast_possible_truncation,
      reason = "IR streams are f32: a double sample rounds to nearest"
    )]
    Precision::Double => fill(out, bytes.as_chunks::<8>().0, |&sample| {
      f64::from_le_bytes(sample) as f32
    }),
  }
}

/// Writes `convert` of each of `samples` to the slot of `out` at the same index.
///
/// On the current rayon pool when the run has at least [`PARALLEL_SAMPLES`], else on the calling thread.
///
/// # Panics
///
/// If `out` and `samples` differ in length.
fn fill<const N: usize>(out: &mut [f32], samples: &[[u8; N]], convert: impl Fn(&[u8; N]) -> f32 + Sync + Send) {
  assert_eq!(
    out.len(),
    samples.len(),
    "the output holds {} samples and the input {}",
    out.len(),
    samples.len()
  );

  if samples.len() < PARALLEL_SAMPLES {
    for (slot, sample) in out.iter_mut().zip(samples) {
      *slot = convert(sample);
    }
  } else {
    out
      .par_iter_mut()
      .zip(samples)
      .with_min_len(TASK_SAMPLES)
      .for_each(|(slot, sample)| *slot = convert(sample));
  }
}

/// The little-endian samples `bytes` of `precision` as `f32`, borrowed when they already are that.
///
/// `single` samples on a little-endian machine are `f32` as they lie, so when `bytes` is aligned for `f32` the
/// result is `bytes` itself and nothing is copied. Otherwise the samples are converted into `scratch`, as
/// [`to_f32_le`] converts them, and the result is `scratch`. Trailing bytes short of a whole sample are ignored
/// either way.
///
/// # Arguments
///
/// * `bytes` - The samples, little-endian.
/// * `scratch` - Where the samples are converted when they cannot be borrowed; left untouched when they can.
///
/// # Examples
///
/// ```
/// use the_adapter::samples::{Precision, as_f32_le};
///
/// let bytes: Vec<u8> = [0.5_f64, 0.25].iter().flat_map(|v| v.to_le_bytes()).collect();
/// let mut scratch = Vec::new();
/// assert_eq!(as_f32_le(&bytes, Precision::Double, &mut scratch), [0.5, 0.25]);
/// ```
#[must_use]
pub fn as_f32_le<'a>(bytes: &'a [u8], precision: Precision, scratch: &'a mut Vec<f32>) -> &'a [f32] {
  if precision == Precision::Single && cfg!(target_endian = "little") {
    let whole = &bytes[..bytes.len() - bytes.len() % 4];

    // The cast fails only for bytes that do not start on an `f32` boundary; those are copied below.
    if let Ok(samples) = bytemuck::try_cast_slice(whole) {
      return samples;
    }
  }

  to_f32_le(bytes, precision, scratch);

  scratch
}

/// What rounding a column of doubles to `f32` changes.
///
/// # Examples
///
/// ```
/// use the_adapter::samples::RoundingLoss;
///
/// let none = RoundingLoss::default();
/// assert_eq!((none.changed, none.max_abs), (0, 0.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RoundingLoss {
  /// Values whose rounding changes them by more than zero (a NaN or an infinity never counts).
  pub changed: u64,
  /// The largest absolute change; zero when none changed.
  pub max_abs: f64,
}

/// The absolute change rounding `value` to `f32` makes; NaN for a NaN and for an infinity.
#[expect(clippy::cast_possible_truncation, reason = "the rounding the lowering does")]
fn lost(value: f64) -> f64 {
  (value - f64::from(value as f32)).abs()
}

impl RoundingLoss {
  /// Counts what rounding `value` to `f32` loses.
  fn add(&mut self, value: f64) {
    let lost = lost(value);

    // A NaN is greater than nothing, so a NaN and an infinity (whose changes are NaN) do not pass this test.
    if lost > 0.0 {
      self.changed += 1;
      self.max_abs = self.max_abs.max(lost);
    }
  }
}

// A running maximum carried from one value to the next is a chain the processor must follow value by value. Keeping
// `LANES` separate counts and maxima, value `i` going to lane `i % LANES`, breaks the chain: a block of `LANES`
// values is straight-line code that compiles to vector instructions. A count is a sum of whole numbers and a maximum
// does not depend on the order of its values, so the merged result is exactly what one lane would give.
/// What rounding every value of `blocks` to `f32` loses, [`LANES`] values at a time.
fn loss_of_blocks(blocks: impl Iterator<Item = [f64; LANES]>) -> RoundingLoss {
  let mut changed = [0_u64; LANES];
  let mut max_abs = [0.0_f64; LANES];

  for values in blocks {
    for ((count, largest), value) in changed.iter_mut().zip(&mut max_abs).zip(values) {
      let lost = lost(value);

      // Both tests are false for a NaN, as the one in `RoundingLoss::add` is.
      *count += u64::from(lost > 0.0);

      if lost > *largest {
        *largest = lost;
      }
    }
  }

  RoundingLoss {
    changed: changed.iter().sum(),
    max_abs: max_abs.into_iter().fold(0.0, f64::max),
  }
}

// Kept on the calling thread: its callers hand it one short column at a time (a time axis, say), never a recording's
// samples, so there is not enough here to split.
/// What rounding each little-endian `f64` of `bytes` to `f32` loses.
///
/// A value counts when `|v - (v as f32)| > 0`, so a NaN (whose difference is NaN) and an infinity (likewise) never
/// count. Trailing bytes short of a whole value are ignored.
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
  let (blocks, rest) = bytes.as_chunks::<8>().0.as_chunks::<LANES>();
  let mut total = loss_of_blocks(blocks.iter().map(|block| block.map(f64::from_le_bytes)));

  for &value in rest {
    total.add(f64::from_le_bytes(value));
  }

  total
}

// Kept on the calling thread, for the reason given above `rounding_loss`.
/// What rounding one `f64` column of interleaved rows to `f32` loses.
///
/// [`rounding_loss`] over the value at byte `offset` of every `row_bytes`-byte row of `rows`.
///
/// One call scans a whole run of rows, where calling [`rounding_loss`] once per row would pay a call per sample.
/// Trailing bytes short of a whole row are ignored. Rows too short to hold a value at `offset` (and rows of no
/// bytes) hold none: the result is then empty.
///
/// # Arguments
///
/// * `rows` - The rows, one after another: each `row_bytes` bytes of little-endian `f64` channels.
/// * `row_bytes` - Bytes per row: 8 times the number of channels.
/// * `offset` - The byte offset of the column in a row: 8 times the channel's index.
///
/// # Examples
///
/// ```
/// use the_adapter::samples::rounding_loss_column;
///
/// // Two rows of two channels: a time that f32 holds exactly, and a value it does not.
/// let rows: Vec<u8> = [0.5_f64, 0.1, 1.5, 0.1].iter().flat_map(|v| v.to_le_bytes()).collect();
/// assert_eq!(rounding_loss_column(&rows, 16, 0).changed, 0);
/// assert_eq!(rounding_loss_column(&rows, 16, 8).changed, 2);
/// ```
#[must_use]
pub fn rounding_loss_column(rows: &[u8], row_bytes: usize, offset: usize) -> RoundingLoss {
  if offset.checked_add(8).is_none_or(|end| end > row_bytes) {
    return RoundingLoss::default();
  }

  // The column's value in the row that starts `start` bytes into `rows`. Every row asked for is whole, so it holds
  // the 8 bytes; the zero stands for a row that is not, and loses nothing.
  let value = |rows: &[u8], start: usize| {
    rows[start + offset..]
      .first_chunk::<8>()
      .map_or(0.0, |&bytes| f64::from_le_bytes(bytes))
  };

  // A block length that overflows is longer than any slice: every row then lands in the remainder.
  let blocks = rows.chunks_exact(row_bytes.saturating_mul(LANES));
  let rest = blocks.remainder();
  let mut total = loss_of_blocks(blocks.map(|block| std::array::from_fn(|lane| value(block, lane * row_bytes))));

  for row in 0..rest.len() / row_bytes {
    total.add(value(rest, row * row_bytes));
  }

  total
}

#[cfg(test)]
mod tests;
