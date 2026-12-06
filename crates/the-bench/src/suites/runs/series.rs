//! The dashboard's reduction of a series to at most two points per pixel.

use the::dash::api::{Axis, Point, reduce};
use the::store::Key;

use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Points of the series the reduction runs over, at full size.
const POINTS: usize = 1_000_000;

/// The same in a quick run.
const QUICK_POINTS: usize = 10_000;

/// The width of the plot the series is reduced for, in pixels: the widest the dashboard sends by default.
const PX: usize = 900;

/// A series of `count` points: a loss that falls with noise, one point per unit.
fn series(count: usize) -> Vec<Point> {
  (0..count)
    .map(|at| {
      #[expect(clippy::cast_precision_loss, reason = "a series has far fewer than 2^52 points")]
      let step = at as f64;

      Point {
        u: at as u64,
        epoch: None,
        t: step * 0.01,
        // A slow fall under a wobble of two frequencies, so every bucket has a distinct minimum and maximum.
        y: 1.0 / (1.0 + step * 1e-4) + 0.05 * (step * 0.37).sin() + 0.02 * (step * 0.011).cos(),
        seq: at as u64,
        lost: false,
        attempt: 1,
        artifact: None,
      }
    })
    .collect()
}

/// The benchmark `series/downsample-1e6`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the reduction keeps more than two points per pixel and the last point, or loses the
/// last point.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let count = suite.sized(POINTS, QUICK_POINTS);
  let mut kept = 0;

  suite.bench("series/downsample-1e6", |b| {
    let points = series(count);
    let run = Key::from_bytes([7; 32]);

    #[expect(clippy::cast_precision_loss, reason = "a series has far fewer than 2^52 points")]
    let newest = count.saturating_sub(1) as f64;

    b.throughput_items(count as u64);

    b.try_iter(|| {
      let sent = reduce(&run, &points, Axis::Units, PX);

      check(
        sent.len() <= 2 * PX + 1,
        "at most two points per pixel, and the last point",
      )?;

      check(
        sent.last().is_some_and(|last| (last.x - newest).abs() < 0.5),
        "the newest point is always sent",
      )?;

      kept = sent.len();

      Ok(sent)
    })
  })?;

  // A filtered-out benchmark never ran, so there is nothing to say about it.
  if kept > 0 {
    suite.note(format!(
      "series: {count} points reduced for {PX} pixels leave {kept}; a quick run reduces {QUICK_POINTS} and the name \
       describes the full run"
    ));
  }

  Ok(())
}
