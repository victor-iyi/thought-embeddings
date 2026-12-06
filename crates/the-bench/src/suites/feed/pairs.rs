//! The paired benchmarks: whole steps with each side of a choice the design left open, their results checked equal
//! before either is timed.
//!
//! A step is the feed's next batch, the encoder forward from it, a backward pass from the sum of the sentence
//! vectors, and a wait for the device: everything between two optimiser updates except the update. So a pair says
//! whether the device ever waits for the feed, and which side of the choice it waits less on.

use the::compute::Compute;
use the::compute::ops::sum_all;
use the::nn::batch::FitOp;
use the::nn::dropout::Mode;
use the::nn::model::Model;
use the::train::feed::{Feed, FeedMode, FeedOptions, MaskSource, Rungs};

use super::rig::{LazyRig, Rig, SEED, next};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::compute::device::sync;

/// Steps one iteration of a pair runs, at full size.
const STEPS: usize = 4;

/// The same in a quick run.
const QUICK_STEPS: usize = 2;

/// How the results of two sides are compared.
#[derive(Clone, Copy, Debug)]
struct Check {
  /// The mode the sentence vectors are made in: evaluation has no dropout, training has the masks of the step.
  mode: Mode,
  /// The most the two sides' vectors may differ, relative to the larger of the value and 1.
  tolerance: f64,
}

/// One side of a pair.
#[derive(Clone, Copy)]
struct Side {
  /// The benchmark's name.
  name: &'static str,
  /// The feed options of this side.
  options: fn(&Rig) -> FeedOptions,
}

/// What a pair is, and what to print when the side that is not the default is the faster.
struct Pair {
  /// The default side first, the other second.
  sides: [Side; 2],
  /// How the sides' results are held equal.
  check: Check,
  /// The line a machine on which the second side wins should set, as a recipe's `[exec]` writes it.
  exec_line: &'static str,
}

/// The sentence vectors the first step of a feed makes.
///
/// # Errors
///
/// [`BenchError::Other`] for a feed that fails or a tensor that cannot be read back.
fn first_vectors(rig: &Rig, model: &Model, options: &FeedOptions, mode: Mode) -> Result<Vec<f32>, BenchError> {
  let mut feed = rig.feed(options)?;
  let fit = rig.fit(&feed)?;
  let (batch, _) = next(&mut feed)?;

  model
    .encode(&batch, &fit, mode)
    .into_data()
    .convert::<f32>()
    .try_to_vec::<f32>()
    .map_err(|error| BenchError::other(format!("{error:?}")))
}

/// The largest difference of two vectors, relative to the larger of the value and 1.
///
/// # Errors
///
/// [`BenchError::Check`] when the two are empty or of different lengths: there is nothing to compare, or the two
/// sides made different shapes.
fn difference(a: &[f32], b: &[f32]) -> Result<f64, BenchError> {
  check(
    !a.is_empty() && a.len() == b.len(),
    "both sides make sentence vectors of one shape",
  )?;

  Ok(
    a.iter()
      .zip(b)
      .map(|(x, y)| f64::from((x - y).abs()) / f64::from(x.abs().max(y.abs()).max(1.0)))
      .fold(0.0, f64::max),
  )
}

/// Runs the first step of each side of `pair` through one model and holds the two results equal to the pair's bound.
///
/// Returns how far apart they were.
///
/// # Errors
///
/// [`BenchError::Check`] if the two sides' vectors differ in shape or by more than the pair allows; the errors of a
/// feed or the model.
fn agree(rig: &Rig, pair: &Pair) -> Result<f64, BenchError> {
  let model = rig.model(SEED)?;
  let [first, second] = &pair.sides;

  let a = first_vectors(rig, &model, &(first.options)(rig), pair.check.mode)?;
  let c = first_vectors(rig, &model, &(second.options)(rig), pair.check.mode)?;
  let gap = difference(&a, &c)?;

  check(gap <= pair.check.tolerance, "both sides give the same sentence vectors")?;

  Ok(gap)
}

/// One step: the feed's next batch, forward and backward from the sum of the sentence vectors, and a wait.
///
/// # Errors
///
/// [`BenchError::Other`] for a feed or a device that fails.
fn step(compute: &Compute, model: &Model, feed: &mut Feed, fit: &FitOp) -> Result<(), BenchError> {
  let (batch, plan) = next(feed)?;
  let gradients = sum_all(model.encode(&batch, fit, Mode::Train)).backward();

  sync(compute)?;
  drop(gradients);
  feed.recycle(plan);

  Ok(())
}

/// Runs `pair`: equal results first, then each side's whole step timed, then which side wins.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a side fails, or if the two sides' results differ by more than the pair allows.
fn run(suite: &mut Suite, lazy: &mut LazyRig, pair: &Pair) -> Result<(), BenchError> {
  let steps = suite.sized(STEPS, QUICK_STEPS);
  let mut measured_difference = None;

  for side in pair.sides {
    suite.bench(side.name, |b| {
      let rig = lazy.get(b.scratch())?;
      let model = rig.model(SEED)?;

      // Both sides' first batches run through the same model before anything is timed; the first side to run says.
      if measured_difference.is_none() {
        measured_difference = Some(agree(rig, pair)?);
      }

      let mut feed = rig.feed(&(side.options)(rig))?;
      let fit = rig.fit(&feed)?;

      b.throughput_items(steps as u64);

      b.try_iter(|| {
        for _ in 0..steps {
          step(rig.compute, &model, &mut feed, &fit)?;
        }

        Ok(())
      })
    })?;
  }

  let [first, second] = &pair.sides;

  if let Some(gap) = measured_difference {
    suite.note(format!(
      "{} against {}: the sentence vectors of their first steps differ by at most {gap:.1e}, relative to max(|x|, 1)",
      first.name, second.name
    ));
  }

  // A quick run is one sample on tiny shapes: it says nothing about which side is faster.
  if !suite.quick()
    && let (Some(default), Some(other)) = (suite.stats(first.name), suite.stats(second.name))
  {
    let ratio = other.median_ns / default.median_ns;
    // The two spreads, as shares of their medians: a gap inside them is not a difference this run can tell.
    let spread = (default.mad_ns / default.median_ns) + (other.mad_ns / other.median_ns);

    suite.note(if ratio < 1.0 - spread {
      format!(
        "{} took {ratio:.2} times the time of {} on this machine, past the two spreads ({:.1}%): set {} to use it \
         (nothing else changes)",
        second.name,
        first.name,
        spread * 100.0,
        pair.exec_line
      )
    } else {
      format!(
        "{} took {ratio:.2} times the time of {}, not past the two spreads ({:.1}%) in its favour: the default stands",
        second.name,
        first.name,
        spread * 100.0
      )
    });
  }

  Ok(())
}

/// The options of a stream feed with the ladder's window count rounded to `windows`.
fn laddered(rig: &Rig, windows: Rungs) -> FeedOptions {
  let mut options = rig.options(FeedMode::Stream, MaskSource::Host);
  options.ladder.windows = windows;

  options
}

/// `step/resident` against `step/stream`.
fn feeds() -> Pair {
  Pair {
    sides: [
      Side {
        name: "step/resident",
        options: |rig| rig.options(FeedMode::Resident, MaskSource::Host),
      },
      Side {
        name: "step/stream",
        options: |rig| rig.options(FeedMode::Stream, MaskSource::Host),
      },
    ],
    // The two feeds give the same bits on Flex; the bound is the one a device that reorders sums is held to.
    check: Check {
      mode: Mode::Evaluate,
      tolerance: 1e-5,
    },
    exec_line: "`[exec] feed = \"stream\"`",
  }
}

/// `ladder/pow2` against `ladder/step64`.
fn ladders() -> Pair {
  Pair {
    sides: [
      Side {
        name: "ladder/pow2",
        options: |rig| laddered(rig, Rungs::Pow2 { min: 8 }),
      },
      Side {
        name: "ladder/step64",
        options: |rig| laddered(rig, Rungs::Step(64)),
      },
    ],
    // Padding changes the shape of the matrix products, not the maths: the vectors agree to rounding.
    check: Check {
      mode: Mode::Evaluate,
      tolerance: 1e-4,
    },
    exec_line: "`[exec.ladder] windows = \"step64\"`",
  }
}

/// `step/masks-host` against `step/masks-device`.
fn masks() -> Pair {
  Pair {
    sides: [
      Side {
        name: "step/masks-host",
        options: |rig| rig.options(FeedMode::Stream, MaskSource::Host),
      },
      Side {
        name: "step/masks-device",
        options: |rig| rig.options(FeedMode::Stream, MaskSource::Device),
      },
    ],
    // Dropout is on: the host and the device draw the same bits from the same keys.
    check: Check {
      mode: Mode::Train,
      tolerance: 1e-5,
    },
    exec_line: "`[exec] masks = \"device\"`",
  }
}

/// The pairs `step/resident` against `step/stream`, `ladder/pow2` against `ladder/step64`, and
/// `step/masks-host` against `step/masks-device`.
///
/// # Errors
///
/// As [`run`].
pub(super) fn benchmarks(suite: &mut Suite, lazy: &mut LazyRig) -> Result<(), BenchError> {
  for pair in [feeds(), ladders(), masks()] {
    run(suite, lazy, &pair)?;
  }

  Ok(())
}

/// The padding of one epoch under each ladder, as notes: the padded samples a step's tiles hold over the samples its
/// windows have. The stem reads every sample of a tile alike, so this is the ratio of its padded multiply-adds to its
/// exact ones; for the layers after it, which work per token, it is a proxy.
///
/// # Errors
///
/// [`BenchError::Other`] for a feed that fails.
pub(super) fn waste(suite: &mut Suite, slot: Option<&Rig>) -> Result<(), BenchError> {
  let Some(rig) = slot else {
    return Ok(());
  };

  for (name, windows) in [("pow2", Rungs::Pow2 { min: 8 }), ("step64", Rungs::Step(64))] {
    if suite.median_ns(&format!("ladder/{name}")).is_none() {
      continue;
    }

    let options = FeedOptions {
      plan_only: true,
      ..laddered(rig, windows)
    };
    let mut feed = rig.feed(&options)?;
    let (mut padded, mut exact, mut tiles) = (0_u64, 0_u64, 0_u64);

    while let Some(plan) = feed.next_plan().map_err(BenchError::other)? {
      for tile in &plan.tiles {
        padded += u64::from(tile.shape.windows) * tile.shape.samples() as u64;
        exact += tile.len.iter().map(|&rows| u64::from(rows)).sum::<u64>();
        tiles += 1;
      }

      feed.recycle(plan);
    }

    #[expect(clippy::cast_precision_loss, reason = "sample counts of one epoch, far below 2^53")]
    let factor = padded as f64 / exact.max(1) as f64;

    suite.note(format!(
      "ladder/{name}: one epoch cuts {tiles} tiles holding {padded} padded samples for {exact} real ones: a waste \
       factor of {factor:.2} (padded samples over real ones: the stem's padded multiply-adds over its exact ones, a \
       proxy for the layers after it)"
    ));
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::suites::feed::rig;
  use crate::testing::TestResult;

  #[test]
  fn two_equal_vectors_differ_by_nothing_and_a_gap_is_relative_to_at_least_one() -> TestResult {
    assert!(difference(&[1.0, -2.0, 0.5], &[1.0, -2.0, 0.5])?.abs() < f64::MIN_POSITIVE);

    // Small values are compared against 1, so a gap of 0.25 between 0.25 and 0.5 is a quarter.
    assert!((difference(&[0.25], &[0.5])? - 0.25).abs() < 1e-9);

    // Large values are compared against themselves: a gap of 10 in 1000 is one percent.
    assert!((difference(&[1000.0], &[990.0])? - 0.01).abs() < 1e-6);

    Ok(())
  }

  #[test]
  fn vectors_of_two_shapes_or_none_at_all_are_refused_not_truncated() {
    assert!(difference(&[1.0, 2.0], &[1.0]).is_err());
    assert!(difference(&[], &[]).is_err());
  }

  /// Runs `pair`'s check on a quick rig, as the benchmark does before timing either side.
  fn agrees(pair: &Pair) -> TestResult {
    let rig = rig::for_tests()?;
    let gap = agree(&rig, pair)?;

    assert!(gap <= pair.check.tolerance, "{gap:e}");

    Ok(())
  }

  #[test]
  fn resident_and_stream_feeds_give_the_same_first_sentence_vectors_on_flex() -> TestResult {
    agrees(&feeds())
  }

  #[test]
  fn pow2_and_step64_ladders_give_the_same_first_sentence_vectors_on_flex() -> TestResult {
    agrees(&ladders())
  }

  #[test]
  fn host_and_device_masks_give_the_same_first_training_vectors_on_flex() -> TestResult {
    agrees(&masks())
  }
}
