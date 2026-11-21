//! Tests of the statistics, the sampling plan and the bencher.

use std::time::Duration;

use super::*;
use crate::scratch::Scratch;
use crate::testing::TestResult;

/// A bencher for a benchmark called `test`, with no scratch space.
fn bencher(mode: Mode, scratch: &Scratch) -> Bencher<'_> {
  Bencher::new("test", mode, scratch)
}

#[test]
fn known_samples_give_known_statistics() {
  // Sorted they are 1 2 3 4 100; their distances from the median 3 are 2 1 0 1 97, whose median is 1.
  assert_eq!(
    Stats::from_samples(&[100.0, 2.0, 4.0, 1.0, 3.0]),
    Some(Stats {
      samples: 5,
      min_ns: 1.0,
      median_ns: 3.0,
      mean_ns: 22.0,
      mad_ns: 1.0,
    })
  );

  // An even count takes the mean of the two middle samples, for the median and for the deviation alike.
  assert_eq!(
    Stats::from_samples(&[4.0, 1.0, 3.0, 2.0]),
    Some(Stats {
      samples: 4,
      min_ns: 1.0,
      median_ns: 2.5,
      mean_ns: 2.5,
      mad_ns: 1.0,
    })
  );

  assert_eq!(Stats::from_samples(&[7.0]), Some(one_sample(7.0)));
  assert_eq!(Stats::from_samples(&[]), None);
}

#[test]
fn the_spread_is_the_deviation_as_a_share_of_the_median() {
  let stats = Stats::from_samples(&[90.0, 100.0, 110.0]);

  assert_eq!(stats.map(|stats| stats.spread().to_bits()), Some(0.1_f64.to_bits()));

  assert_eq!(
    one_sample(0.0).spread().to_bits(),
    0.0_f64.to_bits(),
    "a zero median has no spread"
  );
}

#[test]
fn a_sample_runs_enough_iterations_to_last_ten_milliseconds() {
  assert_eq!(iterations_per_sample(1e6), 10, "a millisecond each");

  assert_eq!(
    iterations_per_sample(3e6),
    4,
    "rounded up, so the sample is not shorter"
  );

  assert_eq!(iterations_per_sample(9_999_999.0), 2);
  assert_eq!(iterations_per_sample(10e6), 1);
  assert_eq!(iterations_per_sample(25e6), 1, "at least one iteration");
  assert_eq!(iterations_per_sample(3e9), 1);
  assert_eq!(iterations_per_sample(1.0), MAX_ITERATIONS, "a nanosecond each");
}

#[test]
fn a_routine_too_fast_to_time_gets_the_most_iterations_not_a_division_by_zero() {
  for estimate in [0.5, 0.0, -1.0, f64::NAN] {
    assert_eq!(iterations_per_sample(estimate), MAX_ITERATIONS, "{estimate}");
  }
}

#[test]
fn sampling_stops_at_twenty_samples_or_after_the_budget_once_five_are_in() {
  let (fast, spent, unspent) = (1e6, BUDGET, Duration::from_millis(500));

  assert!(!enough(0, spent, fast, None));

  assert!(
    !enough(4, spent, fast, None),
    "five samples at least, however long they take"
  );

  assert!(enough(5, spent, fast, None));
  assert!(!enough(5, unspent, fast, None));
  assert!(!enough(19, unspent, fast, None));
  assert!(enough(20, Duration::ZERO, fast, None), "twenty samples at most");
}

#[test]
fn a_routine_slower_than_a_second_needs_only_three_samples() {
  assert!(!enough(2, BUDGET, 1e9, None));
  assert!(enough(3, BUDGET, 1e9, None));
  assert!(!enough(3, BUDGET, 0.999e9, None), "just under a second is not slow");
}

#[test]
fn a_requested_number_of_samples_is_taken_exactly_whatever_the_time() {
  assert!(!enough(6, Duration::from_mins(1), 5e9, Some(7)));
  assert!(enough(7, Duration::ZERO, 1.0, Some(7)));
  assert!(!enough(0, BUDGET, 1.0, Some(0)), "nothing cannot be asked for");
  assert!(enough(1, Duration::ZERO, 1.0, Some(0)));
}

#[test]
fn throughput_is_the_amount_per_iteration_over_the_median_time() {
  let rate = Throughput::Bytes(1 << 30).per_second(0.5e9);

  assert_eq!(
    rate.to_bits(),
    f64::from(1_u32 << 31).to_bits(),
    "a GiB in half a second"
  );

  let rate = Throughput::Items(12).per_second(1e6);
  assert_eq!(rate.to_bits(), 12_000.0_f64.to_bits(), "twelve items in a millisecond");
}

#[test]
fn quick_mode_runs_the_routine_exactly_once() -> TestResult {
  let scratch = Scratch::under(None);
  let mut b = bencher(Mode::Quick, &scratch);
  let mut runs = 0;

  b.throughput_items(3);
  b.iter(|| runs += 1);

  let (timing, throughput) = b.finish()?;

  assert_eq!(runs, 1);
  assert_eq!((timing.stats.samples, timing.iterations), (1, 1));
  assert_eq!(timing.stats.mad_ns.to_bits(), 0.0_f64.to_bits());
  assert_eq!(throughput, Some(Throughput::Items(3)));

  Ok(())
}

#[test]
fn a_full_measurement_warms_up_then_takes_the_samples_asked_for() -> TestResult {
  let scratch = Scratch::under(None);
  let mut b = bencher(Mode::Full, &scratch);
  let mut runs = 0_u64;

  b.samples(3);
  b.iter(|| runs += 1);

  let (timing, _) = b.finish()?;

  assert_eq!(timing.stats.samples, 3);
  assert!(timing.iterations >= 1);
  assert!(timing.stats.min_ns <= timing.stats.median_ns);

  // Three samples and the counted runs, on top of a warm-up of at least one run.
  assert!(
    runs > 3 * timing.iterations + HEAP_RUNS as u64,
    "{runs} runs for {} per sample",
    timing.iterations
  );

  Ok(())
}

#[test]
fn every_iteration_gets_a_fresh_input_from_the_set_up() -> TestResult {
  for mode in [Mode::Quick, Mode::Full] {
    let scratch = Scratch::under(None);
    let mut b = bencher(mode, &scratch);
    let (mut made, mut used) = (0_u64, Vec::new());

    b.samples(2);

    b.iter_with_setup(
      || {
        made += 1;

        made
      },
      |input| used.push(input),
    );

    b.finish()?;

    assert!(made >= 1);

    assert_eq!(
      used,
      (1..=made).collect::<Vec<_>>(),
      "each input is used once, in order"
    );
  }

  Ok(())
}

#[test]
fn the_first_error_of_a_routine_stops_the_benchmark() {
  let scratch = Scratch::under(None);
  let mut b = bencher(Mode::Full, &scratch);
  let mut runs = 0;

  let measured = b.try_iter(|| {
    runs += 1;

    if runs == 3 {
      return Err(BenchError::Check("the third run fails".to_owned()));
    }

    Ok(runs)
  });

  assert!(matches!(measured, Err(BenchError::Check(_))));
  assert_eq!(runs, 3, "nothing runs after the failure");

  assert!(
    matches!(b.finish(), Err(BenchError::NotMeasuredOnce(_))),
    "a failed benchmark has no figures"
  );
}

#[test]
fn an_error_of_the_set_up_stops_the_benchmark_before_the_routine_runs() {
  let scratch = Scratch::under(None);
  let mut b = bencher(Mode::Quick, &scratch);
  let mut ran = false;

  let measured = b.try_iter_with_setup(
    || Err::<(), _>(BenchError::NoScratch),
    |()| {
      ran = true;

      Ok(())
    },
  );

  assert!(matches!(measured, Err(BenchError::NoScratch)));
  assert!(!ran);
}

#[test]
fn a_benchmark_must_measure_exactly_once() {
  let scratch = Scratch::under(None);

  let unmeasured = bencher(Mode::Quick, &scratch);
  assert!(matches!(unmeasured.finish(), Err(BenchError::NotMeasuredOnce(name)) if name == "test"));

  let mut twice = bencher(Mode::Quick, &scratch);
  twice.iter(|| 1);
  twice.iter(|| 2);

  assert!(matches!(twice.finish(), Err(BenchError::NotMeasuredOnce(_))));

  let mut twice = bencher(Mode::Quick, &scratch);
  twice.iter(|| 1);

  assert!(matches!(twice.try_iter(|| Ok(2)), Err(BenchError::NotMeasuredOnce(_))));
}

#[test]
fn a_process_without_the_counting_allocator_reports_no_heap_figures() -> TestResult {
  let scratch = Scratch::under(None);
  let mut b = bencher(Mode::Quick, &scratch);

  b.iter(|| vec![0_u8; 4096]);

  // This test binary keeps the default allocator, so nothing can have been counted.
  assert!(!Tracking::installed());
  assert_eq!(b.finish()?.0.heap, None);

  Ok(())
}

#[test]
fn a_benchmark_without_scratch_space_is_told_so() {
  let scratch = Scratch::under(None);
  let b = bencher(Mode::Quick, &scratch);

  assert!(matches!(b.scratch_dir(), Err(BenchError::NoScratch)));
  assert!(matches!(b.scratch_store(), Err(BenchError::NoScratch)));
  assert!(matches!(b.scratch().dir(), Err(BenchError::NoScratch)));
}

#[test]
fn the_child_of_a_process_benchmark_runs_the_routine_once_timed_or_once_counted() -> TestResult {
  for mode in [Mode::TimedOnce, Mode::CountedOnce] {
    let scratch = Scratch::under(None);
    let mut b = bencher(mode, &scratch);
    let mut runs = 0;

    b.iter(|| runs += 1);

    let (timing, _) = b.finish()?;

    assert_eq!(runs, 1, "{mode:?}");
    assert_eq!((timing.stats.samples, timing.iterations), (1, 1), "{mode:?}");
    assert_eq!(timing.heap_range, None, "one counted run has no range: {mode:?}");
  }

  Ok(())
}

#[test]
fn the_heap_figures_are_the_smallest_seen_and_the_range_is_how_far_they_spread() {
  let heap = |peak_bytes, allocations, allocated_bytes| Heap {
    peak_bytes,
    allocations,
    allocated_bytes,
  };

  // Each figure is the smallest of its own column, even when the smallest come from different runs.
  assert_eq!(
    heap_spread(&[heap(17, 250, 900), heap(11, 293, 800), heap(16, 248, 950)]),
    Some((heap(11, 248, 800), heap(6, 45, 150)))
  );

  assert_eq!(
    heap_spread(&[heap(4096, 1, 4096); 3]),
    Some((heap(4096, 1, 4096), heap(0, 0, 0))),
    "a body whose figures are exact has no range"
  );

  assert_eq!(heap_spread(&[]), None);
}

/// A counter and a reader of it, for a routine that adds to the counter.
fn counter() -> (std::sync::Arc<std::sync::atomic::AtomicU64>, impl Fn() -> u64 + 'static) {
  let count = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
  let read = {
    let count = std::sync::Arc::clone(&count);
    move || count.load(std::sync::atomic::Ordering::SeqCst)
  };

  (count, read)
}

#[test]
fn ops_count_only_the_routine_and_are_exact() -> TestResult {
  use std::sync::atomic::Ordering::SeqCst;

  for mode in [Mode::Quick, Mode::Full] {
    let scratch = Scratch::under(None);
    let (count, read) = counter();
    let mut b = bencher(mode, &scratch);

    b.samples(5).ops("tier calls", read);

    // The set-up asks for 100 and the routine for 3: only the routine's are counted.
    b.iter_with_setup(
      || {
        count.fetch_add(100, SeqCst);
      },
      |()| {
        count.fetch_add(3, SeqCst);
      },
    );

    let (timing, _) = b.finish()?;

    assert_eq!(
      timing.ops,
      Some(Ops {
        what: "tier calls".to_owned(),
        count: 3,
        range: 0
      }),
      "{mode:?}"
    );
  }

  Ok(())
}

#[test]
fn ops_that_vary_report_their_span() -> TestResult {
  use std::sync::Arc;
  use std::sync::atomic::AtomicU64;
  use std::sync::atomic::Ordering::SeqCst;

  let scratch = Scratch::under(None);
  let count = Arc::new(AtomicU64::new(0));
  let reads = Arc::new(AtomicU64::new(0));
  let mut b = bencher(Mode::Full, &scratch);

  let read = {
    let (count, reads) = (Arc::clone(&count), Arc::clone(&reads));

    move || {
      reads.fetch_add(1, SeqCst);
      count.load(SeqCst)
    }
  };

  b.samples(5).ops("requests", read);

  // The counter is read twice around each counted run, so the routine sees an odd number of reads while counted:
  // 1, 3, 5 for the three counted runs, which ask 3, 5, 3.
  b.iter(|| {
    let asked = if (reads.load(SeqCst) / 2).is_multiple_of(2) {
      3
    } else {
      5
    };
    count.fetch_add(asked, SeqCst);
  });

  let (timing, _) = b.finish()?;
  let ops = timing.ops.ok_or("no ops")?;

  assert_eq!((ops.what.as_str(), ops.count, ops.range), ("requests", 3, 2));

  Ok(())
}

#[test]
fn ops_are_read_around_the_one_run_of_a_bench_once_and_not_at_all_unnamed() -> TestResult {
  use std::sync::atomic::Ordering::SeqCst;

  let scratch = Scratch::under(None);
  let (count, read) = counter();
  let mut once = bencher(Mode::TimedOnce, &scratch);

  once.ops("requests", read);
  once.iter(|| count.fetch_add(7, SeqCst));

  assert_eq!(once.finish()?.0.ops.map(|ops| (ops.count, ops.range)), Some((7, 0)));

  let mut plain = bencher(Mode::Quick, &scratch);

  plain.iter(|| ());

  assert_eq!(plain.finish()?.0.ops, None);

  Ok(())
}
