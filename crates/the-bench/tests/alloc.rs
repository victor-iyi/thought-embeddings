//! The counting allocator, in a process that installs it.
//!
//! A count is exact only while nothing else allocates, and libtest runs tests on threads of its own that allocate
//! whenever they please. So this test has its own `main` (`harness = false`): one thread, one check after another,
//! and every figure compared exactly.

use std::hint::black_box;

use the_bench::{BenchError, Heap, Options, Suite, Tracking};

/// The allocator under test, installed as a bench target installs it.
#[global_allocator]
static ALLOCATOR: Tracking = Tracking;

/// One mebibyte, in bytes.
const MIB: usize = 1 << 20;

/// A check and the promise it is named for.
type Check = (&'static str, fn());

/// An empty vector with room for exactly `bytes` bytes: one allocation of that size.
fn block(bytes: usize) -> Vec<u8> {
  black_box(Vec::with_capacity(bytes))
}

/// The figures of a body that made `allocations` allocations of `allocated` bytes and peaked at `peak` bytes.
fn figures(peak: usize, allocations: u64, allocated: usize) -> Heap {
  Heap {
    peak_bytes: peak as u64,
    allocations,
    allocated_bytes: allocated as u64,
  }
}

/// Outside a measurement the allocator counts nothing, however much is allocated.
fn counting_off_costs_no_counts() {
  let before = Tracking::counted();

  drop(block(MIB));

  let strings: Vec<String> = (0..1000).map(|number| number.to_string()).collect();
  drop(black_box(strings));

  assert_eq!(Tracking::counted(), before);
}

/// One allocation of a known size is one allocation of that size, and the heap peaks at it.
fn a_known_allocation_is_counted() {
  let before = Tracking::counted();
  let (kept, heap) = Tracking::measure(|| block(MIB));

  assert_eq!(heap, Some(figures(MIB, 1, MIB)));
  assert_eq!(kept.capacity(), MIB);
  assert_eq!(Tracking::counted(), before + 1);
}

/// The peak is the most that was live at once, not the total allocated and not what is live at the end.
fn the_peak_is_right_for_a_body_that_allocates_and_frees() {
  let ((), heap) = Tracking::measure(|| {
    let first = block(MIB);
    let second = block(2 * MIB);

    // Three mebibytes are live here: the peak.
    drop(first);
    drop(second);

    // Back up to one: the peak stays where it was.
    drop(block(MIB));
  });

  assert_eq!(heap, Some(figures(3 * MIB, 3, 4 * MIB)));
}

/// Freeing a block that was allocated before the measurement takes the heap below its start: the peak is zero.
fn a_body_that_only_frees_has_no_peak() {
  let earlier = block(MIB);
  let ((), heap) = Tracking::measure(move || drop(earlier));

  assert_eq!(heap, Some(figures(0, 0, 0)));
}

/// Growing a block in place of allocating a new one counts as one more allocation, of the whole new size.
fn a_reallocation_counts_its_new_size() {
  let (grown, heap) = Tracking::measure(|| {
    let mut bytes = block(16);
    bytes.reserve_exact(64);

    black_box(bytes)
  });

  assert_eq!(grown.capacity(), 64);
  assert_eq!(heap, Some(figures(64, 2, 16 + 64)));
}

/// Every thread is counted, so the work a body hands to other threads is part of its figure.
fn other_threads_are_counted_too() {
  let ((), heap) = Tracking::measure(|| {
    std::thread::scope(|scope| {
      scope.spawn(|| drop(block(MIB)));
    });
  });

  // Starting the thread allocates as well, so these are lower bounds.
  let heap = heap.unwrap_or_default();

  assert!(
    heap.peak_bytes >= MIB as u64 && heap.allocated_bytes >= MIB as u64,
    "{heap:?}"
  );

  assert!(heap.allocations >= 1, "{heap:?}");
}

/// The counters are process-wide, so a measurement started inside another one reports no figures of its own.
fn a_measurement_inside_another_reports_nothing() {
  let (inner, outer) = Tracking::measure(|| {
    let (kept, inner) = Tracking::measure(|| block(MIB));
    drop(kept);

    inner
  });

  assert_eq!(inner, None);

  assert_eq!(
    outer,
    Some(figures(MIB, 1, MIB)),
    "the outer measurement still counts the inner body"
  );

  // The outer one ended, so the next measurement counts again.
  assert_eq!(Tracking::measure(|| drop(block(8))).1, Some(figures(8, 1, 8)));
}

/// A body that panics ends its measurement: counting is off afterwards and the next measurement works.
fn a_panicking_body_does_not_leave_counting_on() {
  let hook = std::panic::take_hook();
  std::panic::set_hook(Box::new(|_| {}));

  let panicked = std::panic::catch_unwind(|| {
    Tracking::measure(|| {
      assert!(black_box(false), "a failing benchmark body");
    })
  });

  std::panic::set_hook(hook);
  assert!(panicked.is_err());

  let before = Tracking::counted();
  drop(block(MIB));

  assert_eq!(Tracking::counted(), before, "counting is off again");
  assert_eq!(Tracking::measure(|| drop(block(8))).1, Some(figures(8, 1, 8)));
}

/// A benchmark's heap figures are those of its routine alone: its set-up and its inputs are not counted.
fn a_benchmark_reports_the_heap_of_its_routine_alone() {
  let suite = |suite: &mut Suite| -> Result<(), BenchError> {
    suite.bench("heap/routine", |b| {
      // Set-up allocates too; none of it may show.
      let table: Vec<String> = (0..100).map(|number| number.to_string()).collect();

      b.iter(|| (block(MIB), table.len()));
    })?;

    suite.bench("heap/with-set-up", |b| {
      b.iter_with_setup(|| block(2 * MIB), |input| (input, block(MIB)));
    })
  };

  let run = match the_bench::run("alloc", suite, &Options::quick()) {
    Ok(run) => run,
    Err(error) => panic!("the suite runs: {error}"),
  };

  let heaps: Vec<Option<Heap>> = run.report.measurements.iter().map(|m| m.heap).collect();

  assert_eq!(heaps, [Some(figures(MIB, 1, MIB)), Some(figures(MIB, 1, MIB))]);
  assert!(!run.table().contains("n/a"), "{}", run.table());
}

/// Runs every check in turn; the first one that fails ends the process with its panic.
fn main() {
  // One thread in the whole process, rayon's pool included: the main thread is the pool's only worker, so no
  // worker starting up or going to sleep can allocate in the middle of a count.
  let pool = rayon::ThreadPoolBuilder::new()
    .num_threads(1)
    .use_current_thread()
    .build_global();

  assert!(pool.is_ok(), "{pool:?}");
  assert!(Tracking::installed(), "this process installs the allocator");

  let checks: [Check; 9] = [
    ("counting_off_costs_no_counts", counting_off_costs_no_counts),
    ("a_known_allocation_is_counted", a_known_allocation_is_counted),
    (
      "the_peak_is_right_for_a_body_that_allocates_and_frees",
      the_peak_is_right_for_a_body_that_allocates_and_frees,
    ),
    ("a_body_that_only_frees_has_no_peak", a_body_that_only_frees_has_no_peak),
    ("a_reallocation_counts_its_new_size", a_reallocation_counts_its_new_size),
    ("other_threads_are_counted_too", other_threads_are_counted_too),
    (
      "a_measurement_inside_another_reports_nothing",
      a_measurement_inside_another_reports_nothing,
    ),
    (
      "a_panicking_body_does_not_leave_counting_on",
      a_panicking_body_does_not_leave_counting_on,
    ),
    (
      "a_benchmark_reports_the_heap_of_its_routine_alone",
      a_benchmark_reports_the_heap_of_its_routine_alone,
    ),
  ];

  for (name, check) in checks {
    check();
    println!("test {name} ... ok");
  }
}
