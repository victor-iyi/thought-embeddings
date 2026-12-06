//! Tests of a whole run: what is saved, what is compared, and what a failure does.

use super::*;
use crate::report::PIN;
use crate::testing::TestResult;

/// A suite of two fast benchmarks; one sample each keeps a full run short.
fn two(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("sum/small", |b| {
    b.samples(1);
    b.iter(|| (0..100_u64).sum::<u64>());
  })?;

  suite.bench("sum/large", |b| {
    b.samples(1);
    b.throughput_items(10_000);
    b.iter(|| (0..10_000_u64).sum::<u64>());
  })
}

/// The names a run measured, in order.
fn names(run: &Run) -> Vec<&str> {
  run.report.measurements.iter().map(|m| m.name.as_str()).collect()
}

#[test]
fn a_quick_run_measures_everything_and_saves_and_compares_nothing() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let home = Home::in_store(store.clone());

  let run = run_in(&home, "two", two, &Options::quick())?;

  assert_eq!(names(&run), ["sum/small", "sum/large"]);
  assert_eq!(run.report.suite, "two");
  assert_eq!(run.report.format, FORMAT);
  assert!(run.report.options.quick);
  assert!(matches!(&run.record, Record::NotSaved { why } if why.contains("quick")));
  assert!(matches!(&run.baseline, Baseline::Missing { why } if why.contains("quick")));
  assert_eq!(run.deltas, Vec::new());

  assert_eq!(store.pinned(PIN)?, None);
  assert_eq!(store.status()?.artifacts, 0);

  Ok(())
}

#[test]
fn a_full_run_is_saved_and_the_next_one_is_compared_with_it() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let home = Home::in_store(store.clone());

  let first = run_in(&home, "two", two, &Options::full())?;

  let Record::Saved(first_saved) = &first.record else {
    return Err("the first full run is saved".into());
  };

  assert_eq!(store.pinned(PIN)?, Some(first_saved.key));
  assert!(matches!(&first.baseline, Baseline::Missing { why } if why == "there is no earlier two report"));
  assert_eq!(first.deltas, Vec::new());
  assert_eq!(first.report.previous, None);

  let second = run_in(&home, "two", two, &Options::full())?;

  let Record::Saved(second_saved) = &second.record else {
    return Err("the second full run is saved".into());
  };

  assert_ne!(second_saved.key, first_saved.key, "every run is a new artifact");
  assert_eq!(store.pinned(PIN)?, Some(second_saved.key));
  assert_eq!(second.report.previous, Some(first_saved.key));

  assert!(
    matches!(&second.baseline, Baseline::Found { key, report } if *key == first_saved.key && **report == first.report)
  );

  let compared: Vec<&str> = second.deltas.iter().map(|delta| delta.name.as_str()).collect();
  assert_eq!(compared, ["sum/small", "sum/large"]);

  Ok(())
}

#[test]
fn no_save_compares_with_the_last_report_and_leaves_the_store_as_it_was() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let home = Home::in_store(store.clone());

  let saved = run_in(&home, "two", two, &Options::full())?;
  let pin = store.pinned(PIN)?;

  let options = Options {
    save: false,
    ..Options::full()
  };

  let run = run_in(&home, "two", two, &options)?;

  assert!(matches!(&run.record, Record::NotSaved { why } if why.contains("--no-save")));
  assert!(matches!(&run.baseline, Baseline::Found { report, .. } if **report == saved.report));
  assert_eq!(run.deltas.len(), 2);
  assert_eq!(store.pinned(PIN)?, pin);
  assert_eq!(store.status()?.artifacts, 1);

  Ok(())
}

#[test]
fn a_run_that_measured_nothing_is_not_saved() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let home = Home::in_store(store.clone());

  let options = Options {
    filters: vec!["no-such-benchmark".to_owned()],
    ..Options::full()
  };

  let run = run_in(&home, "two", two, &options)?;

  assert_eq!(names(&run), Vec::<&str>::new());
  assert!(matches!(&run.record, Record::NotSaved { why } if why.contains("nothing was measured")));
  assert_eq!(store.pinned(PIN)?, None);

  Ok(())
}

#[test]
fn a_filtered_run_is_saved_with_its_filter_and_holds_only_what_ran() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let home = Home::in_store(store.clone());

  let options = Options {
    filters: vec!["large".to_owned()],
    ..Options::full()
  };

  let run = run_in(&home, "two", two, &options)?;

  assert_eq!(names(&run), ["sum/large"]);
  assert!(matches!(run.record, Record::Saved(_)));

  let key = store.pinned(PIN)?.ok_or("pinned")?;
  let saved = Report::load(&store, &key)?.ok_or("saved")?;

  assert_eq!(saved, run.report);
  assert_eq!(saved.options.filters, ["large"]);

  Ok(())
}

#[test]
fn a_failing_benchmark_fails_the_run_and_nothing_is_saved() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let home = Home::in_store(store.clone());

  let failing = |suite: &mut Suite| {
    two(suite)?;

    suite.bench("fails", |b| {
      b.try_iter(|| Err::<u8, _>(BenchError::Check("never true".to_owned())))
    })
  };

  let run = run_in(&home, "two", failing, &Options::full());

  assert!(matches!(run, Err(BenchError::Benchmark { name, .. }) if name == "fails"));

  assert_eq!(
    store.pinned(PIN)?,
    None,
    "a suite that failed half-way leaves no report"
  );

  Ok(())
}

#[test]
fn scratch_space_is_under_the_tmp_folder_of_the_store_the_run_is_given() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let home = Home::in_store(store.clone());
  let mut seen = None;

  let suite = |suite: &mut Suite| {
    suite.bench("scratch/dir", |b| {
      let dir = b.scratch_dir()?;
      seen = dir.path().parent().map(std::path::Path::to_path_buf);

      b.iter(|| 1);

      Ok(())
    })
  };

  run_in(&home, "scratch", suite, &Options::quick())?;

  assert_eq!(seen, Some(store.root().join("tmp")));
  assert_eq!(home.store.as_ref().map(Store::root), Some(store.root()));

  assert_eq!(
    std::fs::read_dir(store.root().join("tmp"))?.count(),
    0,
    "scratch is removed when done"
  );

  Ok(())
}

#[test]
fn a_quick_run_or_a_child_from_the_default_home_opens_no_store() -> TestResult {
  let home = Home::locate(&Options::quick())?;

  assert!(home.store.is_none());

  // A full run's child measures one routine; its parent owns the report.
  let child = Options {
    child: Some("corpus/build".to_owned()),
    ..Options::full()
  };

  assert!(Home::locate(&child)?.store.is_none());

  Ok(())
}

#[test]
fn the_suite_is_named_after_the_last_segment_of_its_functions_path() {
  assert_eq!(suite_name("the_bench::suites::store"), "store");

  assert_eq!(
    suite_name("the_bench :: suites :: store"),
    "store",
    "as stringify! may space it"
  );

  assert_eq!(suite_name("store"), "store");
}

#[test]
fn a_failed_benchmark_prints_its_cause() {
  let error = BenchError::Benchmark {
    name: "store/publish".to_owned(),
    source: Box::new(BenchError::Check("the artifact was created".to_owned())),
  };

  assert_eq!(
    failure("store", &error),
    concat!(
      r#"the-bench store: benchmark "store/publish" failed: "#,
      "a benchmark's own check did not hold: the artifact was created"
    )
  );
}
