//! The synthetic signal the suites store: deterministic samples that compress about as a recording does.
//!
//! A reader of a compressed file spends most of its time inflating, and how fast it inflates depends on how well its
//! input compresses. Random bytes do not compress at all, and a pure wave compresses far better than anything
//! recorded. This signal sits between the two: a slow wave plus noise, rounded to a fixed step.

use rayon::prelude::*;

use crate::suite::mix;

/// Samples in one period of the wave.
const PERIOD: u16 = 256;

/// The wave's amplitude, in microvolts.
const AMPLITUDE: f32 = 20.0;

/// Distinct noise values added to a sample.
const NOISE_LEVELS: u16 = 4096;

/// Microvolts between neighbouring noise values.
const NOISE_STEP: f32 = 0.01;

// The coarser the step, the fewer distinct values a sample takes and the better the signal compresses.
/// The step every sample is rounded to, in microvolts.
const QUANTUM: f32 = 0.0035;

// Each sample depends only on its position, so the values are the same however many threads fill the buffer.
/// `len` samples of signal number `seed`, in microvolts: the same on every machine and every run, filled on all
/// cores. Two seeds give two signals with the same wave and different noise.
pub(crate) fn signal(len: usize, seed: u64) -> Vec<f32> {
  let noise = mix(seed);

  (0..len)
    .into_par_iter()
    .map(|index| sample(noise, index as u64))
    .collect()
}

/// Sample `index` of the signal whose noise stream is `noise`.
fn sample(noise: u64, index: u64) -> f32 {
  let level = mix(noise ^ index) % u64::from(NOISE_LEVELS);
  let value = wave(index % u64::from(PERIOD)) * AMPLITUDE + small(level) * NOISE_STEP;

  (value / QUANTUM).round() * QUANTUM
}

// Two parabolas instead of a sine: only additions and multiplications, which give the same bits on every machine,
// where a library's sine may differ in its last bit from one system to the next.
/// The wave at `step` of its [`PERIOD`]: up to 1 over the first half, down to -1 over the second.
fn wave(step: u64) -> f32 {
  let turn = 2.0 * small(step) / f32::from(PERIOD);

  if turn < 1.0 {
    4.0 * turn * (1.0 - turn)
  } else {
    -4.0 * (turn - 1.0) * (2.0 - turn)
  }
}

/// A count below 65,536 as a float, exactly.
fn small(count: u64) -> f32 {
  f32::from(u16::try_from(count).unwrap_or(u16::MAX))
}

#[cfg(test)]
mod tests {
  use std::io::Write as _;

  use flate2::Compression;
  use flate2::write::ZlibEncoder;

  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn a_signal_is_the_same_every_time_and_a_longer_one_starts_with_the_shorter() {
    let signal_a = signal(10_000, 7);

    assert_eq!(signal_a, signal(10_000, 7));
    assert_eq!(signal_a[..100], signal(100, 7)[..]);
    assert_ne!(signal_a, signal(10_000, 8), "another seed is another signal");
  }

  #[test]
  fn every_sample_is_finite_and_within_the_wave_plus_its_noise() {
    let reach = AMPLITUDE + f32::from(NOISE_LEVELS) * NOISE_STEP + QUANTUM;

    assert!(
      signal(4 * usize::from(PERIOD), 1)
        .iter()
        .all(|sample| sample.is_finite() && sample.abs() <= reach)
    );
  }

  #[test]
  fn the_wave_rises_to_one_falls_to_minus_one_and_closes_its_period() {
    let period = u64::from(PERIOD);

    assert_eq!(
      [wave(0), wave(period / 4), wave(period / 2), wave(3 * period / 4)],
      [0.0, 1.0, 0.0, -1.0]
    );

    assert!(wave(period - 1) < 0.0 && wave(period - 1) > -0.1);
  }

  // A file of recorded samples shrinks a little under deflate, never by half and never not at all; the readers are
  // measured on input that does the same.
  #[test]
  fn deflate_shrinks_the_signal_a_little_as_it_does_a_recording() -> TestResult {
    let samples = signal(1 << 18, 3);
    let bytes: Vec<u8> = samples.iter().flat_map(|sample| sample.to_le_bytes()).collect();

    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    encoder.write_all(&bytes)?;

    let stored = encoder.finish()?.len();

    assert!(stored * 10 < bytes.len() * 9, "{stored} of {} bytes", bytes.len());
    assert!(stored * 10 > bytes.len() * 6, "{stored} of {} bytes", bytes.len());

    Ok(())
  }
}
