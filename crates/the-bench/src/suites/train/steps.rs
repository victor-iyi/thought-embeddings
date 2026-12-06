//! Whether composing a run from parts costs anything: the same updates written by hand and run through the stack, and
//! how long one machine holds its speed.

use std::cell::Cell;
use std::time::{Duration, Instant};

use the::compute::Backend;
use the::store::Key;
use the::train::FinishedRun;
use the::train::feed::FeedMode;

use super::Shared;
use super::composed::{self, end_weights, exec, finish, finish_timed, last_update_at};
use super::direct::Direct;
use crate::error::{BenchError, check};
use crate::measure::median;
use crate::suite::Suite;
use crate::suites::compute::device::sync;
use crate::suites::feed::rig::{Rig, SEED};

/// How long `sustained/10min` runs, in a full run.
const SUSTAINED: Duration = Duration::from_secs(600);

/// The length of a stretch `sustained/10min` takes one median over.
const STRETCH: Duration = Duration::from_secs(60);

/// The median of `values`, sorted in place first; 0 for none.
fn median_of(values: &mut [f64]) -> f64 {
  values.sort_by(f64::total_cmp);

  median(values)
}

/// The hand-written loop and a run through the stack, both trained once from the same seed.
pub(super) struct Agreement {
  /// The weights digest the loop ends with.
  pub(super) direct: Key,
  /// The weights digest of the run's last full state.
  pub(super) stacked: Key,
  /// The run.
  pub(super) run: FinishedRun,
  /// The updates each trained.
  pub(super) total: u64,
}

/// Whether the weights must be the same bit for bit: Flex runs both on one set of kernels in one order. A device that
/// reorders sums gives the same run only to rounding, which the weights digest cannot tell from a different run.
fn exact(rig: &Rig) -> bool {
  rig.compute.identity().id.backend == Backend::Flex
}

/// Trains one epoch with the hand-written loop and one run of the rig's recipe through the stack, both at the first
/// seed, and holds their end weights equal on Flex.
///
/// # Errors
///
/// [`BenchError::Check`] if the two end with different weights on Flex; the errors of either.
pub(super) fn agree(rig: &Rig) -> Result<Agreement, BenchError> {
  let mut probe = Direct::new(rig, SEED, FeedMode::Stream)?;
  let total = probe.total();

  while probe.done() < total {
    probe.update()?;
  }

  probe.settle()?;

  let run = finish(rig, &composed::spec(rig, SEED, "base")?, &exec())?;
  let (direct, stacked) = (probe.weights()?, end_weights(rig, &run, total)?);

  check(
    !exact(rig) || direct == stacked,
    "the hand-written loop and the stack end with the same weights",
  )?;

  Ok(Agreement {
    direct,
    stacked,
    run,
    total,
  })
}

/// The benchmarks `step/direct` and `step/composed`.
///
/// Both train the same updates from the same seed. The loop's modules are built before its clock; a composed run is
/// timed whole, and its program's updates alone are read from its log, from the program's start to its last update,
/// for the like-for-like ratio.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a run fails, or if the hand-written loop and any run of the stack end with different
/// weights on Flex.
pub(super) fn benchmarks(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  let counter = Cell::new(0_u64);
  let mut agreed: Option<(Key, u64)> = None;
  let mut timed: Vec<(FinishedRun, f64)> = Vec::new();

  suite.bench("step/direct", |b| {
    let rig = shared.rig.get(b.scratch())?;

    // The same updates through the stack, once, before either is timed: the weights must be the same.
    let Agreement {
      direct,
      stacked,
      run,
      total,
    } = agree(rig)?;

    agreed = Some((direct, total));
    shared.finished = Some(run);
    shared.notes.push(format!(
      "step: the loop by hand and the stack end with {} weights after {total} updates",
      if direct == stacked {
        "the same"
      } else {
        "different (not Flex)"
      }
    ));

    b.throughput_items(total);

    // The modules are built before the clock, as a run builds its program before its first update.
    b.try_iter_with_setup(
      || Direct::new(rig, SEED, FeedMode::Stream),
      |mut direct| {
        while direct.done() < total {
          direct.update()?;
        }

        direct.settle()?;

        Ok(direct)
      },
    )
  })?;

  suite.bench("step/composed", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let total = rig.updates()?;

    b.throughput_items(total);

    b.try_iter(|| {
      // The loop's seed every time, so each run trains the same updates; a run is keyed by its arm too, so a new arm
      // is a new run where a second start of one would be a hit.
      counter.set(counter.get() + 1);

      let spec = composed::spec(rig, SEED, &format!("base-{}", counter.get()))?;
      let (run, started) = finish_timed(rig, &spec, &exec())?;

      sync(rig.compute)?;
      timed.push((run, started));

      Ok(())
    })
  })?;

  let Some(rig) = shared.rig.built() else {
    return Ok(());
  };

  // Every timed run of the stack trained what the loop trained, and each one's updates alone are read from its log.
  let mut updates = Vec::with_capacity(timed.len());
  let total = match agreed {
    Some((_, total)) => total,
    None => rig.updates()?,
  };

  for (run, started) in &timed {
    if let Some((direct, _)) = agreed {
      check(
        !exact(rig) || end_weights(rig, run, total)? == direct,
        "every timed run of the stack ends with the loop's weights",
      )?;
    }

    updates.push((last_update_at(rig, run, total)? - started) * 1e9);
  }

  if agreed.is_some() && !timed.is_empty() {
    suite.note(format!(
      "step: each of the {} timed runs of the stack ended with the loop's weights{}",
      timed.len(),
      if exact(rig) { "" } else { " (checked on Flex only)" }
    ));
  }

  // A quick run is one sample on tiny shapes: a ratio of its timings says nothing.
  if !suite.quick()
    && let (Some(direct), Some(whole)) = (suite.median_ns("step/direct"), suite.median_ns("step/composed"))
    && !updates.is_empty()
  {
    suite.note(compare(direct, whole, &mut updates));
  }

  Ok(())
}

/// The note on how the stack compares with the hand-written loop, from the loop's median `direct`, the whole run's
/// median `whole` and the program's `updates` of each timed run, in nanoseconds.
///
/// The whole run does all the loop does and more, so a loop slower than it was slowed by something else (another
/// process on the machine, a thermal limit); a ratio of the two would then measure that, and the note says so instead.
fn compare(direct: f64, whole: f64, updates: &mut [f64]) -> String {
  if direct > whole {
    return format!(
      "step: no like-for-like ratio: the hand-written loop ({:.2} s) took longer than the whole run of the stack \
       ({:.2} s), which does the same updates and more, so something else slowed the loop (another process, a thermal \
       limit); run the pair again on a quiet machine",
      direct / 1e9,
      whole / 1e9
    );
  }

  let count = updates.len();
  let stacked = median_of(updates);

  format!(
    "step: like for like, the stack's updates took {:.2} times the hand-written loop's (the program's start to its last \
     update, read from each run's log, median of {count} runs, against the loop with its modules built before the \
     clock); the whole run, with its inputs found in the store, its validation scoring, states, segment, record and \
     pins, took {:.2} times",
    stacked / direct,
    whole / direct
  )
}

/// The benchmark `sustained/10min`, in a full run only: updates one after another for ten minutes, and the median
/// update of each minute.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if an update fails.
pub(super) fn sustained(suite: &mut Suite, shared: &mut Shared) -> Result<(), BenchError> {
  // A machine's speed over ten minutes is the whole point; a quick run has no ten minutes to spend.
  if suite.quick() {
    return Ok(());
  }

  suite.bench_once("sustained/10min", |b| {
    let rig = shared.rig.get(b.scratch())?;
    let mut run = Direct::new(rig, SEED, FeedMode::Stream)?;
    let mut stretches: Vec<Vec<f64>> = vec![Vec::new()];

    let begun = Instant::now();

    b.try_iter(|| {
      let mut updates = 0_u64;

      loop {
        let started = Instant::now();

        run.update()?;
        sync(run.compute())?;

        let stretch = usize::try_from(begun.elapsed().as_secs() / STRETCH.as_secs()).unwrap_or(0);

        while stretches.len() <= stretch {
          stretches.push(Vec::new());
        }

        stretches[stretch].push(started.elapsed().as_secs_f64() * 1e3);
        updates += 1;

        if begun.elapsed() >= SUSTAINED {
          break;
        }
      }

      Ok(updates)
    })?;

    // The last stretch is what is left of a minute when the clock ran out: it speaks for a minute only when it holds
    // about as many updates as the one before it.
    if stretches.len() > 1 && stretches.last().map_or(0, Vec::len) * 2 < stretches[stretches.len() - 2].len() {
      stretches.pop();
    }

    let counts: Vec<usize> = stretches.iter().map(Vec::len).collect();
    let medians: Vec<f64> = stretches.iter_mut().map(|stretch| median_of(stretch)).collect();

    if let (Some(first), Some(last)) = (medians.first(), medians.last()) {
      shared.notes.push(format!(
        "sustained: {} updates in {} whole stretch{} of a minute; the median update took \
         {first:.1} ms in the first stretch and {last:.1} ms in the last, {:.2} times; updates per stretch {counts:?}",
        counts.iter().sum::<usize>(),
        medians.len(),
        if medians.len() == 1 { "" } else { "es" },
        last / first.max(f64::MIN_POSITIVE)
      ));
    }

    Ok(())
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::suites::feed::rig;
  use crate::testing::TestResult;

  #[test]
  fn the_median_of_a_stretch_is_the_middle_of_its_sorted_values_and_none_is_zero() {
    assert!((median_of(&mut [3.0, 1.0, 2.0]) - 2.0).abs() < f64::EPSILON);
    assert!(
      (median_of(&mut [4.0, 1.0, 3.0, 2.0]) - 2.5).abs() < f64::EPSILON,
      "the tables' median"
    );
    assert!(median_of(&mut []).abs() < f64::EPSILON);
  }

  #[test]
  fn a_loop_slower_than_the_whole_run_gets_no_like_for_like_ratio() {
    let refused = compare(3e9, 2e9, &mut [1.5e9]);
    let given = compare(2e9, 3e9, &mut [2.2e9, 2e9, 2.4e9]);

    assert!(refused.contains("no like-for-like ratio"), "{refused}");
    assert!(!refused.contains("times"), "{refused}");
    assert!(
      given.contains("took 1.10 times") && given.contains("took 1.50 times"),
      "{given}"
    );
  }

  #[test]
  fn the_hand_written_loop_and_the_stack_end_with_the_same_weights_on_flex() -> TestResult {
    let rig = rig::for_tests()?;
    let agreement = agree(&rig)?;

    assert_eq!(agreement.direct, agreement.stacked);

    Ok(())
  }
}
