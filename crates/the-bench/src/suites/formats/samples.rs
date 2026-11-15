//! Sample conversion: a source's little-endian columns to the `f32` that THE-IR streams hold.
//!
//! A `single` column is copied bit for bit. A `double` column is rounded, value by value. Both write into one buffer
//! that every iteration reuses, as a lowering does when it converts run after run.

use rayon::prelude::*;
use the::adapter::samples::{Precision, to_f32_le};

use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::signal::signal;

/// Samples in the column, in a full run.
const SAMPLES: usize = 8 << 20;

/// Samples in the column, in a quick run.
const QUICK_SAMPLES: usize = 4 << 10;

/// The conversion benchmarks: `samples/to-f32/*`.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let samples = suite.sized(SAMPLES, QUICK_SAMPLES);

  for (precision, variant) in [(Precision::Single, "single"), (Precision::Double, "double")] {
    suite.bench(&format!("samples/to-f32/{variant}"), |b| {
      let expected = signal(samples, 0);

      let column = match precision {
        Precision::Single => le_bytes(&expected, f32::to_le_bytes),
        Precision::Double => le_bytes(&expected, |sample| f64::from(sample).to_le_bytes()),
      };

      let mut converted = Vec::with_capacity(samples);

      // Every sample here fits an `f32` exactly, so the conversion must give the signal back.
      to_f32_le(&column, precision, &mut converted);
      check(converted == expected, "the column converts back to its samples")?;
      drop(expected);

      b.throughput_bytes(column.len() as u64);

      b.try_iter(|| {
        to_f32_le(&column, precision, &mut converted);
        check(converted.len() == samples, "every sample is converted")?;

        Ok(converted.len())
      })
    })?;
  }

  Ok(())
}

/// `samples` as a column of little-endian values of `N` bytes each, as `encode` writes one; filled on all cores.
fn le_bytes<const N: usize>(samples: &[f32], encode: impl Fn(f32) -> [u8; N] + Sync) -> Vec<u8> {
  let mut bytes = vec![0; samples.len() * N];

  bytes
    .as_chunks_mut::<N>()
    .0
    .par_iter_mut()
    .zip(samples)
    .for_each(|(value, &sample)| *value = encode(sample));

  bytes
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_column_holds_each_sample_in_little_endian_order() {
    let samples = [1.0_f32, -2.5, 0.0];

    assert_eq!(
      le_bytes(&samples, f32::to_le_bytes),
      [0, 0, 0x80, 0x3f, 0, 0, 0x20, 0xc0, 0, 0, 0, 0]
    );

    let doubles = le_bytes(&samples, |sample| f64::from(sample).to_le_bytes());

    assert_eq!(doubles.len(), 24);
    assert_eq!(doubles[..8], 1.0_f64.to_le_bytes());
  }
}
