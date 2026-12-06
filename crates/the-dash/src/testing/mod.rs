//! Synthetic stores for the pages that read THE-IR and the lens, behind the `testing` feature: a continuous recording
//! on a positioned cap with sentences and words ([`signals`]), and a run's embedding space with its labels, projection
//! and report ([`space`]). The example server, the benchmarks and the tests build on them; nothing here names a real
//! dataset.

mod signals;
mod space;

pub use signals::{SIGNALS_STREAM, SignalsSpec, signals};
pub use space::{SpaceSpec, space};

use the_verdict::Stream;

/// A deterministic draw in `[-1, 1)` from `stream`.
fn noise(stream: &mut Stream) -> f32 {
  // The top 24 bits fill an f32's mantissa exactly.
  #[expect(clippy::cast_precision_loss, reason = "24 bits convert exactly")]
  let unit = (stream.next_u64() >> 40) as f32 / (1_u32 << 24) as f32;

  unit.mul_add(2.0, -1.0)
}

/// A count as an `f32`: fixture counts stay far below 2^24, where the conversion is exact.
#[expect(clippy::cast_precision_loss, reason = "fixture counts are far below 2^24")]
const fn small(count: usize) -> f32 {
  count as f32
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn noise_stays_in_its_range_and_repeats_for_a_seed() {
    let mut one = Stream::new(7, 0);
    let mut two = Stream::new(7, 0);
    let drawn: Vec<f32> = (0..1000).map(|_| noise(&mut one)).collect();

    assert!(drawn.iter().all(|value| (-1.0..1.0).contains(value)));
    assert_eq!(drawn[..10], (0..10).map(|_| noise(&mut two)).collect::<Vec<_>>()[..]);
  }
}
