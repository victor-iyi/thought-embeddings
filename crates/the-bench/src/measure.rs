//! Timing: how a benchmark's routine is warmed up, sampled and summed up.
//!
//! What is measured, plainly:
//!
//! 1. **Warm-up.** The routine runs once, then twice, then four times, and so on, until 100 ms have passed. That
//!    starts thread pools, fills caches and gives a first estimate of one iteration.
//! 2. **Samples.** One sample times `k` iterations together and records the time per iteration; `k` is chosen so a
//!    sample lasts about 10 ms (at least one iteration). Sampling stops at 20 samples, or after about 2 s once 5
//!    samples are in (3 for a routine slower than 1 s).
//! 3. **Summary.** [`Stats`] holds the minimum, the median, the mean and the median absolute deviation of the
//!    samples. Nothing is removed as an outlier and nothing is resampled.
//! 4. **Heap.** Three more runs, apart from the timed ones, are counted by [`Tracking`]. Each figure is the smallest
//!    of the three, and how far the three disagree is kept beside it: a routine on several threads can peak higher or
//!    lower from run to run, depending on how its threads interleave.
//!
//! Counting costs time (on many threads, much time), so a timed run never counts. In quick mode the routine runs
//! exactly once, timed and counted together: proof that it runs, not a measurement. The child of a process benchmark
//! runs it once too, either timed or counted, never both.
//! The clock is [`Instant`], and the routine runs on the calling thread; it may use rayon freely.
//!
//! ```
//! use the_bench::Stats;
//!
//! let stats = Stats::from_samples(&[10.0, 12.0, 11.0, 50.0, 9.0]).ok_or("no samples")?;
//! assert_eq!((stats.min_ns, stats.median_ns, stats.mad_ns), (9.0, 11.0, 1.0));
//! assert_eq!(stats.mean_ns, 18.4, "one slow sample moves the mean, not the median");
//! # Ok::<(), &str>(())
//! ```

use std::hint::black_box;
use std::rc::Rc;
use std::time::{Duration, Instant};

pub use self::ops::Ops;
use self::ops::{OpsReader, Run, around};
pub use self::stats::{Stats, Throughput};
pub(crate) use self::stats::{heap_spread, one_sample, to_f64};
// Only the fixture suites read a median of their own samples.
#[cfg(feature = "fixtures")]
pub(crate) use self::stats::median;
use crate::alloc::{Heap, Tracking};
use crate::error::BenchError;
use crate::scratch::{Scratch, ScratchStore};

/// How long the routine is run before any sample is taken.
const WARM_UP: Duration = Duration::from_millis(100);

/// How long one sample should last, in nanoseconds: long enough that reading the clock twice does not show.
const SAMPLE_NS: f64 = 10e6;

/// The most iterations one sample runs: what a routine of one nanosecond needs to fill [`SAMPLE_NS`].
const MAX_ITERATIONS: u64 = 10_000_000;

/// Sampling stops here at the latest.
const MAX_SAMPLES: usize = 20;

/// Sampling goes on past [`BUDGET`] until this many samples are in.
const MIN_SAMPLES: usize = 5;

/// [`MIN_SAMPLES`] for a routine at least [`SLOW_NS`] long.
const MIN_SAMPLES_SLOW: usize = 3;

/// An iteration this long, in nanoseconds, makes a routine slow: one second.
const SLOW_NS: f64 = 1e9;

/// About how long sampling may take before it stops early.
const BUDGET: Duration = Duration::from_secs(2);

// Three runs tell an exact figure (all three agree) from one that moves with thread timing, at the cost of two more
// runs of the routine.
/// How many runs of a full measurement are counted for the heap.
const HEAP_RUNS: usize = 3;

/// The time per iteration of a batch, in nanoseconds.
fn per_iteration(time: Duration, iterations: u64) -> f64 {
  time.as_secs_f64() * 1e9 / to_f64(iterations)
}

#[expect(
  clippy::cast_possible_truncation,
  clippy::cast_sign_loss,
  reason = "the value is clamped to 1..=MAX_ITERATIONS first"
)]
/// How many iterations one sample runs, for a routine that takes about `estimate_ns`: enough to last
/// [`SAMPLE_NS`], at least one, at most [`MAX_ITERATIONS`].
pub(crate) fn iterations_per_sample(estimate_ns: f64) -> u64 {
  if estimate_ns.is_nan() || estimate_ns <= 0.0 {
    return MAX_ITERATIONS;
  }

  (SAMPLE_NS / estimate_ns).ceil().clamp(1.0, to_f64(MAX_ITERATIONS)) as u64
}

/// Whether sampling is over after `taken` samples and `elapsed` of sampling.
///
/// With `requested` samples the answer is exactly that many. Otherwise it is [`MAX_SAMPLES`], or fewer once
/// [`BUDGET`] is spent and the minimum is in.
pub(crate) fn enough(taken: usize, elapsed: Duration, estimate_ns: f64, requested: Option<usize>) -> bool {
  if let Some(requested) = requested {
    return taken >= requested.max(1);
  }

  let minimum = if estimate_ns >= SLOW_NS {
    MIN_SAMPLES_SLOW
  } else {
    MIN_SAMPLES
  };

  taken >= MAX_SAMPLES || (taken >= minimum && elapsed >= BUDGET)
}

/// What a [`Bencher`] measured.
#[derive(Debug)]
pub(crate) struct Timing {
  /// The time per iteration.
  pub(crate) stats: Stats,
  /// Iterations per sample.
  pub(crate) iterations: u64,
  /// The heap figures of the counted runs, each the smallest seen; `None` when nothing was counted.
  pub(crate) heap: Option<Heap>,
  /// How far the counted runs disagreed, figure by figure; `None` after a single counted run.
  pub(crate) heap_range: Option<Heap>,
  /// What one iteration asked of the counter, if the benchmark named one.
  pub(crate) ops: Option<Ops>,
}

/// How a [`Bencher`] runs its routine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
  /// Warm up, sample, then count the heap on runs of its own.
  Full,
  /// Run once, timed and counted together: proof that it runs, not a measurement.
  Quick,
  /// Run once, timed, with counting off: the timed child of a process benchmark.
  TimedOnce,
  /// Run once, counted: the heap child of a process benchmark.
  CountedOnce,
}

/// One pass over the routine, as [`Bencher::measure`] asks for it.
enum Pass {
  /// Run this many iterations and time them.
  Timed(u64),
  /// Run one iteration, timed, with the heap counted.
  Counted,
}

/// What a benchmark's closure is handed: it says what to measure, and how to read the result.
///
/// Call exactly one of [`iter`](Self::iter), [`try_iter`](Self::try_iter),
/// [`iter_with_setup`](Self::iter_with_setup) and [`try_iter_with_setup`](Self::try_iter_with_setup), once. Whatever
/// the closure does before that call is set-up and is never timed.
#[derive(Debug)]
pub struct Bencher<'suite> {
  /// The benchmark's name, for errors.
  name: &'suite str,
  /// How the routine is run.
  mode: Mode,
  /// Where scratch folders go.
  scratch: &'suite Scratch,
  /// The exact number of samples asked for, if any.
  samples: Option<usize>,
  /// What one iteration gets through, if said.
  throughput: Option<Throughput>,
  /// The counter a routine is asked about, if said.
  ops: Option<OpsReader>,
  /// The result, once measured.
  timing: Option<Timing>,
  /// The first failure of a call that cannot return one.
  failure: Option<BenchError>,
}

impl<'suite> Bencher<'suite> {
  /// A bencher for the benchmark `name`.
  pub(crate) fn new(name: &'suite str, mode: Mode, scratch: &'suite Scratch) -> Self {
    Self {
      name,
      mode,
      scratch,
      samples: None,
      throughput: None,
      ops: None,
      timing: None,
      failure: None,
    }
  }

  /// Says that one iteration moves `bytes` bytes; the report then shows bytes per second.
  pub fn throughput_bytes(&mut self, bytes: u64) -> &mut Self {
    self.throughput = Some(Throughput::Bytes(bytes));
    self
  }

  /// Says that one iteration walks `items` items; the report then shows items per second.
  pub fn throughput_items(&mut self, items: u64) -> &mut Self {
    self.throughput = Some(Throughput::Items(items));
    self
  }

  // The counter is read on the counted runs only, so reading it (which may take a lock) never touches a timed sample.
  /// Says that one iteration asks a counted probe for `what` operations, which `read` counts; the report then shows
  /// that exact count beside the time.
  ///
  /// `read` is a monotone counter (`move || probe.total()`); the bencher reads it just before and after the
  /// routine of each counted run, never around set-up or timed samples. A run of [`Suite::bench_once`](crate::Suite::bench_once)
  /// is read around its one run. A process benchmark carries no count, because its child's counters are not this
  /// process's. A row carries one count: a second call replaces the first.
  pub fn ops(&mut self, what: &'static str, read: impl Fn() -> u64 + 'static) -> &mut Self {
    self.ops = Some(OpsReader {
      what,
      read: Rc::new(read),
    });
    self
  }

  /// Takes exactly `samples` samples (at least one), however long that lasts.
  pub fn samples(&mut self, samples: usize) -> &mut Self {
    self.samples = Some(samples.max(1));
    self
  }

  /// Where this run's scratch folders are made, for a set-up closure that needs a fresh one every iteration.
  #[must_use]
  pub fn scratch(&self) -> &'suite Scratch {
    self.scratch
  }

  /// A fresh, empty folder for this benchmark's files, removed when dropped. It is on the same disk as the store.
  ///
  /// # Errors
  ///
  /// [`BenchError::NoScratch`] outside a workspace and without `THE_STORE`; [`BenchError::Io`] if the folder cannot
  /// be made.
  pub fn scratch_dir(&self) -> Result<tempfile::TempDir, BenchError> {
    self.scratch.dir()
  }

  /// A fresh, empty store for this benchmark, removed when dropped. It is on the same disk as the real store.
  ///
  /// # Errors
  ///
  /// As [`Bencher::scratch_dir`], and [`BenchError::Store`] if the store cannot be opened.
  pub fn scratch_store(&self) -> Result<ScratchStore, BenchError> {
    self.scratch.store()
  }

  /// Measures a routine that cannot fail. Its result goes through [`black_box`], so the work is not optimised away.
  ///
  /// The result is dropped inside the timed part. Use [`try_iter`](Self::try_iter) for a routine that returns a
  /// `Result`: here an error would be measured as if it were the work.
  #[expect(
    clippy::iter_not_returning_iterator,
    reason = "the name Rust's benchmark harnesses give this method; nothing is iterated over"
  )]
  pub fn iter<T>(&mut self, mut routine: impl FnMut() -> T) {
    let measured = self.try_iter(|| Ok(routine()));

    self.keep_failure(measured);
  }

  /// Measures a routine that can fail. The first error stops the benchmark and fails the suite.
  ///
  /// # Errors
  ///
  /// The routine's first error, and [`BenchError::NotMeasuredOnce`] on a second measurement in one benchmark.
  pub fn try_iter<T>(&mut self, mut routine: impl FnMut() -> Result<T, BenchError>) -> Result<(), BenchError> {
    let reader = self.ops.clone();
    let reads_timed = self.mode == Mode::TimedOnce;

    self.measure(reader.as_ref(), |pass| match pass {
      Pass::Timed(iterations) => {
        let timed = || {
          let start = Instant::now();

          for _ in 0..iterations {
            black_box(routine()?);
          }

          Ok::<_, BenchError>(start.elapsed())
        };

        let (time, ops) = around(reader.as_ref().filter(|_| reads_timed), timed);

        Ok(Run {
          time: time?,
          heap: None,
          ops,
        })
      }
      Pass::Counted => {
        let counted = || {
          Tracking::measure(|| {
            let start = Instant::now();
            black_box(routine()?);

            Ok::<_, BenchError>(start.elapsed())
          })
        };

        let ((time, heap), ops) = around(reader.as_ref(), counted);

        Ok(Run { time: time?, heap, ops })
      }
    })
  }

  /// Measures `routine` on a fresh input from `setup` each iteration. Only the routine is timed and counted.
  ///
  /// The routine's result is dropped after the clock stops, so a routine that returns its input does not pay for
  /// freeing it. The clock is read around every call: use this for routines of a microsecond or more.
  pub fn iter_with_setup<I, T>(&mut self, mut setup: impl FnMut() -> I, mut routine: impl FnMut(I) -> T) {
    let measured = self.try_iter_with_setup(|| Ok(setup()), |input| Ok(routine(input)));

    self.keep_failure(measured);
  }

  /// [`iter_with_setup`](Self::iter_with_setup) for a set-up or a routine that can fail.
  ///
  /// # Errors
  ///
  /// The first error of `setup` or `routine`, and [`BenchError::NotMeasuredOnce`] on a second measurement in one
  /// benchmark.
  pub fn try_iter_with_setup<I, T>(
    &mut self,
    mut setup: impl FnMut() -> Result<I, BenchError>,
    mut routine: impl FnMut(I) -> Result<T, BenchError>,
  ) -> Result<(), BenchError> {
    let reader = self.ops.clone();
    let reads_timed = self.mode == Mode::TimedOnce;

    self.measure(reader.as_ref(), |pass| match pass {
      Pass::Timed(iterations) => {
        let mut total = Duration::ZERO;
        let mut ops = None;

        for _ in 0..iterations {
          let input = setup()?;
          let start = Instant::now();

          let (output, grown) = around(reader.as_ref().filter(|_| reads_timed), || routine(input));

          if let Some(grown) = grown {
            *ops.get_or_insert(0) += grown;
          }

          total += start.elapsed();

          drop(black_box(output?));
        }

        Ok(Run {
          time: total,
          heap: None,
          ops,
        })
      }
      Pass::Counted => {
        let input = setup()?;

        let counted = || {
          Tracking::measure(|| {
            let start = Instant::now();
            let output = routine(input);

            (start.elapsed(), output)
          })
        };

        let (((time, output), heap), ops) = around(reader.as_ref(), counted);

        drop(black_box(output?));

        Ok(Run { time, heap, ops })
      }
    })
  }

  /// Remembers the failure of a measuring call that returns nothing, for [`Bencher::finish`] to report.
  fn keep_failure(&mut self, measured: Result<(), BenchError>) {
    if let Err(error) = measured {
      self.failure.get_or_insert(error);
    }
  }

  /// Warms up, samples and counts through `pass`, which runs the routine as each [`Pass`] says and returns the time
  /// spent in the routine alone, and what `reader` saw it ask of its counter.
  fn measure(
    &mut self,
    reader: Option<&OpsReader>,
    mut pass: impl FnMut(Pass) -> Result<Run, BenchError>,
  ) -> Result<(), BenchError> {
    if self.timing.is_some() {
      return Err(BenchError::NotMeasuredOnce(self.name.to_owned()));
    }

    let ops_of = |deltas: &[u64]| reader.and_then(|reader| reader.summed(deltas));

    let once = match self.mode {
      Mode::Full => None,
      Mode::Quick | Mode::CountedOnce => Some(pass(Pass::Counted)?),
      Mode::TimedOnce => Some(pass(Pass::Timed(1))?),
    };

    if let Some(run) = once {
      self.timing = Some(Timing {
        stats: one_sample(per_iteration(run.time, 1)),
        iterations: 1,
        heap: run.heap,
        heap_range: None,
        ops: ops_of(&run.ops.into_iter().collect::<Vec<_>>()),
      });

      return Ok(());
    }

    // Warm up in growing batches; the last batch gives the estimate that sizes a sample.
    let begun = Instant::now();
    let mut batch = 1;

    let estimate_ns = loop {
      let run = pass(Pass::Timed(batch))?;

      if begun.elapsed() >= WARM_UP || batch >= MAX_ITERATIONS {
        break per_iteration(run.time, batch);
      }

      batch *= 2;
    };

    let iterations = iterations_per_sample(estimate_ns);
    let mut samples = Vec::with_capacity(self.samples.unwrap_or(MAX_SAMPLES));
    let begun = Instant::now();

    while !enough(samples.len(), begun.elapsed(), estimate_ns, self.samples) {
      let run = pass(Pass::Timed(iterations))?;
      samples.push(per_iteration(run.time, iterations));
    }

    // The heap and the counter are read on runs of their own, so counting never slows a timed sample.
    let mut heaps = Vec::with_capacity(HEAP_RUNS);
    let mut grown = Vec::with_capacity(HEAP_RUNS);

    for _ in 0..HEAP_RUNS {
      let run = pass(Pass::Counted)?;

      heaps.extend(run.heap);
      grown.extend(run.ops);
    }

    let (heap, heap_range) = heap_spread(&heaps).unzip();
    let ops = ops_of(&grown);

    self.timing = Stats::from_samples(&samples).map(|stats| Timing {
      stats,
      iterations,
      heap,
      heap_range,
      ops,
    });

    Ok(())
  }

  /// The measurement and the throughput, once the benchmark's closure has returned.
  ///
  /// # Errors
  ///
  /// The failure a measuring call could not return, or [`BenchError::NotMeasuredOnce`] if nothing was measured.
  pub(crate) fn finish(self) -> Result<(Timing, Option<Throughput>), BenchError> {
    if let Some(error) = self.failure {
      return Err(error);
    }

    let timing = self
      .timing
      .ok_or_else(|| BenchError::NotMeasuredOnce(self.name.to_owned()))?;

    Ok((timing, self.throughput))
  }
}

mod ops;
mod stats;
#[cfg(test)]
mod tests;
