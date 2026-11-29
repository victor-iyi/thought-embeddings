//! Tests of the suite: the filter, the names, the inputs and what a failing benchmark does.

use super::*;
use crate::testing::TestResult;

/// A suite called `test` with no scratch space, run as `options` say.
fn suite(options: Options) -> Suite {
  Suite::new("test", options, Scratch::under(None), None)
}

/// The names of the benchmarks a suite measured, in order.
fn names(suite: Suite) -> Vec<String> {
  let measured = suite.finish().measurements;

  measured.into_iter().map(|measurement| measurement.name).collect()
}

#[test]
fn the_filter_skips_a_benchmark_without_running_its_closure() -> TestResult {
  let options = Options {
    filters: vec!["blake3".to_owned(), "key/large".to_owned()],
    ..Options::quick()
  };

  let mut suite = suite(options);
  let mut ran = Vec::new();

  for name in [
    "blake3/one-core",
    "publish/12x1MiB/plain",
    "recipe/key/large",
    "recipe/key/small",
  ] {
    suite.bench(name, |b| {
      ran.push(name);
      b.iter(|| name.len());
    })?;
  }

  assert_eq!(ran, ["blake3/one-core", "recipe/key/large"]);
  assert_eq!(names(suite), ["blake3/one-core", "recipe/key/large"]);

  Ok(())
}

#[test]
fn a_measurement_carries_what_the_benchmark_said_and_what_the_bencher_measured() -> TestResult {
  let mut suite = suite(Options::quick());

  suite.bench("area/bytes", |b| {
    b.throughput_bytes(1024);
    b.iter(|| 1 + 1);
  })?;

  suite.bench("area/plain", |b| b.iter(|| 1 + 1))?;

  let measured = suite.finish().measurements;

  assert_eq!(measured[0].name, "area/bytes");
  assert_eq!(measured[0].throughput, Some(Throughput::Bytes(1024)));
  assert_eq!((measured[0].time.samples, measured[0].iterations), (1, 1));
  assert_eq!(measured[0].process, None);
  assert_eq!(measured[1].throughput, None);

  Ok(())
}

#[test]
fn a_benchmark_run_once_runs_its_routine_once_in_a_full_run_and_can_be_asked_for_its_timing() -> TestResult {
  let mut suite = suite(Options::default());
  let mut runs = 0;

  suite.bench_once("area/long", |b| b.iter(|| runs += 1))?;

  assert_eq!(runs, 1, "no warm-up, no second sample, no counted run");
  assert!(suite.stats("area/long").is_some_and(|stats| stats.samples == 1));
  assert_eq!(suite.median_ns("area/missing"), None);

  let measured = suite.finish().measurements;

  assert_eq!((measured[0].iterations, measured[0].heap), (1, None));
  assert_eq!(measured[0].process, None);

  Ok(())
}

#[test]
fn a_closure_may_return_nothing_or_a_result() -> TestResult {
  let mut suite = suite(Options::quick());

  suite.bench("returns/nothing", |b| b.iter(|| 1))?;

  suite.bench("returns/ok", |b| {
    crate::check(true, "set-up may use the question mark")?;
    b.iter(|| 1);

    Ok(())
  })?;

  suite.bench("returns/try-iter", |b| b.try_iter(|| Ok(1)))?;

  assert_eq!(names(suite), ["returns/nothing", "returns/ok", "returns/try-iter"]);

  Ok(())
}

#[test]
fn a_name_used_twice_is_refused_even_when_the_filter_hides_it() -> TestResult {
  let mut measured = suite(Options::quick());
  measured.bench("same/name", |b| b.iter(|| 1))?;

  let again = measured.bench("same/name", |b| b.iter(|| 2));
  assert!(matches!(again, Err(BenchError::Duplicate(name)) if name == "same/name"));

  let options = Options {
    filters: vec!["other".to_owned()],
    ..Options::quick()
  };

  let mut hidden = suite(options);
  hidden.bench("same/name", |b| b.iter(|| 1))?;

  assert!(matches!(
    hidden.bench("same/name", |b| b.iter(|| 2)),
    Err(BenchError::Duplicate(_))
  ));

  Ok(())
}

#[test]
fn a_failing_benchmark_fails_the_suite_and_the_error_names_it() {
  let mut suite = suite(Options::quick());

  let set_up = suite.bench("fails/in-set-up", |b| {
    crate::check(false, "the input exists")?;
    b.iter(|| 1);

    Ok(())
  });

  let message = set_up
    .err()
    .map_or_default(|error| the_store::WithCauses(&error).to_string());

  assert_eq!(
    message,
    "benchmark \"fails/in-set-up\" failed: a benchmark's own check failed: expected the input exists"
  );

  let routine = suite.bench("fails/in-routine", |b| {
    b.try_iter(|| Err::<u8, _>(BenchError::Check("the result is right".to_owned())))
  });

  assert!(matches!(routine, Err(BenchError::Benchmark { name, .. }) if name == "fails/in-routine"));

  let unmeasured = suite.bench("fails/to-measure", |_| ());
  assert!(matches!(unmeasured, Err(BenchError::NotMeasuredOnce(name)) if name == "fails/to-measure"));

  assert!(
    suite.finish().measurements.is_empty(),
    "a failed benchmark leaves no measurement"
  );
}

#[test]
fn inputs_are_full_size_in_a_full_run_and_tiny_in_a_quick_one() {
  let (full, quick) = (suite(Options::full()), suite(Options::quick()));

  assert!(!full.quick() && quick.quick());
  assert_eq!((full.sized(256, 8), quick.sized(256, 8)), (256, 8));

  assert_eq!(
    (full.sized([24, 2000], [2, 48]), quick.sized([24, 2000], [2, 48])),
    ([24, 2000], [2, 48]),
    "a whole shape is picked the same way"
  );

  assert_eq!(full.bytes(1 << 20).len(), 1 << 20);
  assert_eq!(quick.bytes(1 << 20).len(), 64 << 10, "at most 64 KiB in quick mode");
  assert_eq!(quick.bytes(1000).len(), 1000, "a small input is not made larger");
  assert_eq!(quick.bytes(1 << 20), full.bytes(64 << 10), "the same bytes, only fewer");
}

#[test]
fn random_bytes_are_the_same_on_one_thread_and_on_many() -> TestResult {
  // Longer than several chunks, with a ragged end.
  let len = 5 * FILL_CHUNK + 13;
  let many = random_bytes(len);

  let one = rayon::ThreadPoolBuilder::new()
    .num_threads(1)
    .build()?
    .install(|| random_bytes(len));

  assert_eq!(many.len(), len);
  assert_eq!(many, one);

  // Each word depends on its position alone, so a shorter buffer is a prefix of a longer one.
  assert_eq!(random_bytes(FILL_CHUNK + 5), many[..FILL_CHUNK + 5]);
  assert_eq!(random_bytes(0), Vec::<u8>::new());

  Ok(())
}

#[test]
fn random_bytes_look_random_enough_not_to_compress() {
  let bytes = random_bytes(1 << 16);
  let mut counts = [0_usize; 256];

  for &byte in &bytes {
    counts[usize::from(byte)] += 1;
  }

  // 256 expected of each value; a stuck generator would leave values out or pile onto a few.
  assert!(counts.iter().all(|&count| (128..512).contains(&count)), "{counts:?}");
}

#[test]
fn notes_reach_the_reader_in_order() {
  let mut suite = suite(Options::quick());

  suite.note("corpus: skipped, pass --corpus <id>");
  suite.note(String::from("second"));

  assert_eq!(suite.finish().notes, ["corpus: skipped, pass --corpus <id>", "second"]);
}

#[test]
fn a_child_process_runs_only_the_process_benchmark_it_was_started_for() -> TestResult {
  let options = Options {
    child: Some("process/wanted".to_owned()),
    ..Options::quick()
  };

  let mut suite = suite(options);
  let mut ran = Vec::new();

  suite.bench("plain/benchmark", |b| {
    ran.push("plain/benchmark");
    b.iter(|| 1);
  })?;

  suite.bench_process("process/other", |b| {
    ran.push("process/other");
    b.iter(|| 1);
  })?;

  assert!(ran.is_empty(), "{ran:?}");

  let finished = suite.finish();
  assert!(!finished.child_ran);

  assert!(
    finished.measurements.is_empty(),
    "a child keeps no report: its parent does"
  );

  Ok(())
}

#[test]
fn the_suite_knows_its_name_and_its_options() {
  let suite = suite(Options::full());

  assert_eq!(suite.name(), "test");
  assert_eq!(suite.options(), &Options::full());
  assert!(matches!(suite.scratch_dir(), Err(BenchError::NoScratch)));
  assert!(matches!(suite.scratch_store(), Err(BenchError::NoScratch)));
}

#[test]
fn the_tuning_folder_is_the_stores_compute_area_else_beside_the_scratch_folders() -> TestResult {
  let (root, store) = crate::testing::store()?;
  let area = store.root().join("local").join("compute");
  let in_store = Suite::new("test", Options::quick(), Scratch::under(None), Some(store));

  assert_eq!(in_store.tuning()?, area);

  let parent = root.path().join("tmp");
  let beside = Suite::new("test", Options::quick(), Scratch::under(Some(parent.clone())), None);

  assert_eq!(
    beside.tuning()?,
    parent.join(format!("{}compute", crate::scratch::SCRATCH_PREFIX))
  );
  assert!(matches!(suite(Options::quick()).tuning(), Err(BenchError::NoScratch)));

  Ok(())
}
