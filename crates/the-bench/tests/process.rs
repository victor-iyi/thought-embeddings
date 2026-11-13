//! A process benchmark, end to end: the parent starts this executable again, the child measures and reports.
//!
//! The child must be an executable whose `main` is the harness's, so this test has its own `main`
//! (`harness = false`) instead of libtest's. Started plainly it is the parent and checks what comes back; started
//! with `--child` it is the child and does what any bench target does.

use std::hint::black_box;
use std::process::{Command, ExitCode};
use std::sync::atomic::{AtomicU64, Ordering};

use the_bench::{BenchError, Heap, Options, Suite, Throughput, Tracking};

/// The counting allocator, as in a bench target: the child's heap figures come from it.
#[global_allocator]
static ALLOCATOR: Tracking = Tracking;

/// The variable that turns the workspace's `.env` off.
const NO_DOTENV: &str = "THE_NO_DOTENV";

/// Bytes the process benchmark allocates and touches: enough to stand out in the child's resident memory.
const BLOCK: usize = 32 << 20;

/// Runs of the probe's routine during which the allocator counted.
static COUNTED_RUNS: AtomicU64 = AtomicU64::new(0);

/// Runs of the probe's routine during which it did not.
static UNCOUNTED_RUNS: AtomicU64 = AtomicU64::new(0);

/// What the parent's checks return.
type CheckResult = Result<(), Box<dyn std::error::Error>>;

/// A suite with one ordinary benchmark and one that runs in a child process.
fn suite(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("in-process/sum", |b| b.iter(|| (0..1000_u64).sum::<u64>()))?;

  suite.bench_process("whole-process/allocate", |b| {
    b.throughput_bytes(BLOCK as u64);

    // Written and read, so every page of the block is resident.
    b.iter(|| {
      let block = black_box(vec![1_u8; BLOCK]);

      block.iter().map(|&byte| u64::from(byte)).sum::<u64>()
    });
  })
}

/// A process benchmark whose routine notes whether the allocator counted while it ran.
fn probe(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench_process("whole-process/probe", |b| {
    b.iter(|| {
      let before = Tracking::counted();
      drop(black_box(Box::new(0_u64)));

      let runs = if Tracking::counted() == before {
        &UNCOUNTED_RUNS
      } else {
        &COUNTED_RUNS
      };
      runs.fetch_add(1, Ordering::Relaxed);
    });
  })
}

/// A suite whose process benchmark the child cannot find: the child runs [`suite`], which has no such benchmark.
fn unknown_to_the_child(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench_process("whole-process/missing", |b| b.iter(|| 1))
}

/// The parent's side: the measurement that comes back carries the child's own figures.
fn a_process_benchmark_reports_the_childs_time_heap_and_resident_memory() -> CheckResult {
  let run = the_bench::run("process", suite, &Options::quick())?;

  let [plain, whole] = &run.report.measurements[..] else {
    return Err(format!("expected two measurements, got {:?}", run.report.measurements).into());
  };

  assert_eq!(plain.name, "in-process/sum");
  assert_eq!(plain.process, None, "an ordinary benchmark has no process figures");

  assert_eq!(whole.name, "whole-process/allocate");
  assert_eq!((whole.time.samples, whole.iterations), (1, 1), "the routine runs once");
  assert!(whole.time.median_ns > 0.0);
  assert_eq!(whole.throughput, Some(Throughput::Bytes(BLOCK as u64)));

  // The heap child is one thread, so its heap figures are exact: one block. The timed child counted nothing.
  assert_eq!(
    whole.heap,
    Some(Heap {
      peak_bytes: BLOCK as u64,
      allocations: 1,
      allocated_bytes: BLOCK as u64,
    })
  );

  let usage = whole.process.ok_or("the child reports its usage")?;

  assert!(usage.max_rss_bytes >= BLOCK as u64, "the block was resident: {usage:?}");

  assert!(
    usage.max_rss_bytes < 64 * BLOCK as u64,
    "bytes, not a larger unit: {usage:?}"
  );

  assert!(usage.user_ns + usage.system_ns > 0, "{usage:?}");

  let table = run.table();
  assert!(table.contains("max RSS") && table.contains("cpu time"), "{table}");

  Ok(())
}

/// The timed child runs the routine with counting off, and the heap child with counting on. Run here, in this
/// process, as each child would run it, so the routine's notes can be read back.
fn the_timed_child_never_counts_and_the_heap_child_does() -> CheckResult {
  for (child_heap, counted, uncounted) in [(false, 0, 1), (true, 1, 0)] {
    COUNTED_RUNS.store(0, Ordering::Relaxed);
    UNCOUNTED_RUNS.store(0, Ordering::Relaxed);

    let options = Options {
      child: Some("whole-process/probe".to_owned()),
      child_heap,
      ..Options::full()
    };

    let run = the_bench::run("process", probe, &options)?;

    assert!(
      run.report.measurements.is_empty(),
      "a child reports on stdout, not in a table"
    );

    assert_eq!(
      (
        COUNTED_RUNS.load(Ordering::Relaxed),
        UNCOUNTED_RUNS.load(Ordering::Relaxed)
      ),
      (counted, uncounted),
      "child_heap: {child_heap}"
    );
  }

  Ok(())
}

/// The parent's side: a child that fails is an error naming the benchmark, not a missing row.
fn a_child_that_fails_fails_the_benchmark() {
  let failed = the_bench::run("process", unknown_to_the_child, &Options::quick());

  assert!(
    matches!(&failed, Err(BenchError::Child { name, .. }) if name == "whole-process/missing"),
    "{failed:?}"
  );
}

/// The parent's checks, one after another.
fn parent() -> CheckResult {
  a_process_benchmark_reports_the_childs_time_heap_and_resident_memory()?;
  println!("test a_process_benchmark_reports_the_childs_time_heap_and_resident_memory ... ok");

  a_child_that_fails_fails_the_benchmark();
  println!("test a_child_that_fails_fails_the_benchmark ... ok");

  the_timed_child_never_counts_and_the_heap_child_does()?;
  println!("test the_timed_child_never_counts_and_the_heap_child_does ... ok");

  Ok(())
}

/// The child when started with `--child`, the parent otherwise.
fn main() -> ExitCode {
  // A test that runs a host keeps the developer's `.env` away from it. The variable cannot be set in this process
  // (that is unsafe once threads exist), so the test starts itself again with it set; its children inherit it.
  if std::env::var_os(NO_DOTENV).is_none_or(|value| value.is_empty()) {
    let again = std::env::current_exe().and_then(|executable| {
      Command::new(executable)
        .args(std::env::args_os().skip(1))
        .env(NO_DOTENV, "1")
        .status()
    });

    return if again.is_ok_and(|status| status.success()) {
      ExitCode::SUCCESS
    } else {
      ExitCode::FAILURE
    };
  }

  // Any other argument is libtest's (a name filter, `--nocapture`), which this test has no use for.
  let is_child = std::env::args_os().any(|argument| argument == "--child");

  if is_child {
    return the_bench::main("process", suite);
  }

  match parent() {
    Ok(()) => ExitCode::SUCCESS,
    Err(error) => {
      eprintln!("{error}");

      ExitCode::FAILURE
    }
  }
}
