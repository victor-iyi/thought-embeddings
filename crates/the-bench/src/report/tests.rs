//! Tests of the saved report: its round trip, the chain of links, the baseline and the comparison.

use the::store::{GcOptions, Producer};

use super::*;
use crate::alloc::Heap;
use crate::testing::{TestResult, machine, measurement, report};

/// The one comparison of a report holding `now` with a report holding `before`.
fn compared(before: Measurement, now: Measurement) -> Option<Delta> {
  let deltas = compare(&report("store", 1, vec![before]), &report("store", 2, vec![now]));

  deltas.into_iter().next()
}

/// The verdict on a median that went from `before` to `now`, with these deviations.
fn verdict(before: (f64, f64), now: (f64, f64)) -> Option<Verdict> {
  compared(measurement("a/b", before.0, before.1), measurement("a/b", now.0, now.1)).map(|delta| delta.verdict)
}

#[test]
fn a_change_within_three_percent_is_the_same_and_one_beyond_it_is_not() {
  // No spread in either run, so the floor decides: 3 % of 1000 is 30.
  assert_eq!(
    verdict((1000.0, 0.0), (1030.0, 0.0)),
    Some(Verdict::Same),
    "exactly 3 % slower"
  );

  assert_eq!(
    verdict((1000.0, 0.0), (970.0, 0.0)),
    Some(Verdict::Same),
    "exactly 3 % faster"
  );

  assert_eq!(verdict((1000.0, 0.0), (1031.0, 0.0)), Some(Verdict::Slower));
  assert_eq!(verdict((1000.0, 0.0), (969.0, 0.0)), Some(Verdict::Faster));
  assert_eq!(verdict((1000.0, 0.0), (1000.0, 0.0)), Some(Verdict::Same));
}

#[test]
fn noisy_runs_need_a_larger_change_before_they_are_told_apart() {
  // Noise is twice the two deviations over the earlier median: 2 * (20 + 30) / 1000 is 10 %.
  assert_eq!(
    verdict((1000.0, 20.0), (1100.0, 30.0)),
    Some(Verdict::Same),
    "exactly at the noise"
  );

  assert_eq!(verdict((1000.0, 20.0), (900.0, 30.0)), Some(Verdict::Same));
  assert_eq!(verdict((1000.0, 20.0), (1101.0, 30.0)), Some(Verdict::Slower));
  assert_eq!(verdict((1000.0, 20.0), (899.0, 30.0)), Some(Verdict::Faster));

  // Spread below the floor changes nothing: 2 * (5 + 5) / 1000 is 2 %, so 3 % still decides.
  assert_eq!(verdict((1000.0, 5.0), (1030.0, 5.0)), Some(Verdict::Same));
  assert_eq!(verdict((1000.0, 5.0), (1031.0, 5.0)), Some(Verdict::Slower));
}

#[test]
fn a_delta_says_how_far_the_median_moved_and_what_counted_as_noise() -> TestResult {
  let delta = compared(measurement("a/b", 200.0, 1.0), measurement("a/b", 150.0, 2.0)).ok_or("compared")?;

  assert_eq!(delta.name, "a/b");
  assert_eq!(delta.change.to_bits(), (-0.25_f64).to_bits(), "a quarter faster");
  assert_eq!(delta.noise.to_bits(), 0.03_f64.to_bits());
  assert_eq!(delta.verdict, Verdict::Faster);

  Ok(())
}

#[test]
fn heap_changes_of_exact_figures_are_reported_exactly_and_only_when_both_runs_counted() -> TestResult {
  let before = measurement("a/b", 100.0, 0.0);

  let grown = Measurement {
    heap: Some(Heap {
      peak_bytes: 4096 + 512,
      allocations: 2,
      allocated_bytes: 9000,
    }),
    ..measurement("a/b", 100.0, 0.0)
  };

  let delta = compared(before.clone(), grown).ok_or("compared")?;
  assert_eq!((delta.peak_bytes, delta.allocations), (Some(512), Some(-1)));
  assert_eq!(delta.verdict, Verdict::Same, "the time did not move");

  let uncounted = Measurement {
    heap: None,
    ..measurement("a/b", 100.0, 0.0)
  };

  let delta = compared(before, uncounted).ok_or("compared")?;
  assert_eq!((delta.peak_bytes, delta.allocations), (None, None));

  Ok(())
}

#[test]
fn a_single_run_is_never_judged_however_far_it_moved() -> TestResult {
  let single = |median_ns| Measurement {
    time: crate::measure::one_sample(median_ns),
    ..measurement("corpus/build", median_ns, 0.0)
  };

  let delta = compared(single(100.0), single(150.0)).ok_or("compared")?;
  assert_eq!(delta.verdict, Verdict::NotJudged);
  assert_eq!(
    delta.change.to_bits(),
    0.5_f64.to_bits(),
    "the change itself is still given"
  );

  // Either side alone is enough to withhold the verdict.
  let delta = compared(measurement("corpus/build", 100.0, 0.0), single(150.0)).ok_or("compared")?;
  assert_eq!(delta.verdict, Verdict::NotJudged);

  Ok(())
}

#[test]
fn a_heap_change_within_the_runs_own_spread_is_no_change() -> TestResult {
  let counted = |peak_bytes, allocations, peak_range, allocation_range| Measurement {
    heap: Some(Heap {
      peak_bytes,
      allocations,
      allocated_bytes: 8192,
    }),
    heap_range: Some(Heap {
      peak_bytes: peak_range,
      allocations: allocation_range,
      allocated_bytes: 0,
    }),
    ..measurement("epochs/build", 100.0, 0.0)
  };

  // A parallel body: peaks of 11 and 16 MiB were both seen, so 12 against 16 is within the spread.
  let delta = compared(
    counted(16 << 20, 250_000, 0, 30_000),
    counted(12 << 20, 270_000, 5 << 20, 20_000),
  )
  .ok_or("compared")?;

  assert_eq!((delta.peak_bytes, delta.allocations), (Some(0), Some(0)));

  // Beyond the spread of both runs together, the change is real.
  let delta = compared(
    counted(16 << 20, 250_000, 1 << 20, 1000),
    counted(40 << 20, 260_000, 1 << 20, 1000),
  )
  .ok_or("compared")?;

  assert_eq!((delta.peak_bytes, delta.allocations), (Some(24 << 20), Some(10_000)));

  Ok(())
}

#[test]
fn only_benchmarks_in_both_reports_are_compared_in_the_new_reports_order() {
  let previous = report(
    "store",
    1,
    vec![
      measurement("b", 100.0, 0.0),
      measurement("gone", 100.0, 0.0),
      measurement("a", 100.0, 0.0),
    ],
  );

  let current = report(
    "store",
    2,
    vec![
      measurement("a", 50.0, 0.0),
      measurement("new", 100.0, 0.0),
      measurement("b", 200.0, 0.0),
    ],
  );

  let deltas = compare(&previous, &current);

  let seen: Vec<(&str, Verdict)> = deltas
    .iter()
    .map(|delta| (delta.name.as_str(), delta.verdict))
    .collect();

  assert_eq!(seen, [("a", Verdict::Faster), ("b", Verdict::Slower)]);
}

#[test]
fn a_benchmark_whose_earlier_median_is_not_a_time_is_not_compared() {
  assert_eq!(verdict((0.0, 0.0), (100.0, 0.0)), None);
  assert_eq!(verdict((f64::NAN, 0.0), (100.0, 0.0)), None);
}

#[test]
fn a_saved_report_reads_back_equal_and_the_pin_moves_to_it() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let mut first = report("store", 1000, vec![measurement("blake3/one-core", 118.25e6, 0.5e6)]);

  let saved = first.save(&store)?;

  assert_eq!(first.previous, None, "the first report of a store links to nothing");
  assert_eq!(store.pinned(PIN)?, Some(saved.key));
  assert!(saved.path.ends_with(REPORT_FILE) && saved.path.is_file());
  assert_eq!(Report::load(&store, &saved.key)?, Some(first.clone()));

  let artifact = store.get(&saved.key)?.ok_or("the report is in the store")?;
  assert_eq!(artifact.manifest.recipe.kind, KIND);
  assert_eq!(artifact.manifest.recipe.producer.name, "the-bench/report");
  assert_eq!(artifact.manifest.recipe.inputs, Vec::new());

  Ok(())
}

#[test]
fn reports_form_a_chain_that_the_pin_keeps_through_garbage_collection() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let mut keys = Vec::new();

  // Suites interleave in one chain: each report links to whatever the pin named before it.
  for (index, suite) in ["store", "formats", "store"].into_iter().enumerate() {
    let mut next = report(suite, 1000 + index as u64, vec![measurement("a/b", 100.0, 1.0)]);
    let saved = next.save(&store)?;

    assert_eq!(next.previous, keys.last().copied());
    assert_eq!(store.pinned(PIN)?, Some(saved.key));

    let artifact = store.get(&saved.key)?.ok_or("saved")?;

    assert_eq!(
      artifact.manifest.recipe.inputs,
      next.previous.into_iter().collect::<Vec<_>>()
    );

    keys.push(saved.key);
  }

  assert_eq!(keys.len(), 3);

  assert!(
    keys[0] != keys[1] && keys[1] != keys[2] && keys[0] != keys[2],
    "every run is a new artifact"
  );

  // Old enough to collect, were they not reachable: only the newest is pinned, the others hang on its inputs.
  let collected = store.gc(GcOptions {
    min_age: std::time::Duration::ZERO,
    ..GcOptions::default()
  })?;

  assert_eq!((collected.kept, collected.unreachable.len()), (3, 0));

  Ok(())
}

#[test]
fn the_baseline_is_the_newest_report_of_the_same_suite_machine_and_profile() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let here = machine();

  assert_eq!(
    baseline(&store, &here, "store")?,
    Baseline::Missing {
      why: "there is no earlier store report".to_owned()
    }
  );

  let mut oldest = report("store", 1, vec![measurement("a/b", 100.0, 1.0)]);
  let oldest_key = oldest.save(&store)?.key;

  let mut wanted = report("store", 2, vec![measurement("a/b", 90.0, 1.0)]);
  let wanted_key = wanted.save(&store)?.key;

  let mut other_suite = report("formats", 3, vec![measurement("a/b", 1.0, 0.0)]);
  other_suite.save(&store)?;

  let mut debug_build = report("store", 4, vec![measurement("a/b", 900.0, 1.0)]);
  debug_build.machine.profile = crate::machine::Profile::Debug;
  debug_build.save(&store)?;

  let mut other_machine = report("store", 5, vec![measurement("a/b", 50.0, 1.0)]);
  other_machine.machine.cpu = "Xeon".to_owned();
  other_machine.save(&store)?;

  // Newer reports of another suite, another profile and another machine are passed over.
  assert_eq!(
    baseline(&store, &here, "store")?,
    Baseline::Found {
      key: wanted_key,
      report: Box::new(wanted)
    }
  );

  assert_ne!(oldest_key, wanted_key);
  assert!(matches!(baseline(&store, &here, "formats")?, Baseline::Found { report, .. } if *report == other_suite));

  Ok(())
}

#[test]
fn a_filtered_report_is_no_baseline_for_a_run_of_other_benchmarks_but_is_for_the_same_filter() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let here = machine();

  let mut full = report(
    "store",
    1,
    vec![
      measurement("blake3/a", 100.0, 1.0),
      measurement("publish/b", 100.0, 1.0),
    ],
  );
  let full_key = full.save(&store)?.key;

  // A later run kept only the blake3 rows, and was saved.
  let mut filtered = report("store", 2, vec![measurement("blake3/a", 100.0, 1.0)]);
  filtered.options.filters = vec!["blake3".to_owned()];
  let filtered_key = filtered.save(&store)?.key;

  // A full run passes the newer partial report over and reaches the full one behind it.
  assert!(matches!(baseline(&store, &here, "store")?, Baseline::Found { key, .. } if key == full_key));

  // So does a run of another filter; the same filter is compared with the partial report.
  let other = vec!["publish".to_owned()];
  let same = vec!["blake3".to_owned()];

  assert!(matches!(baseline_for(&store, &here, "store", &other)?, Baseline::Found { key, .. } if key == full_key));
  assert!(matches!(baseline_for(&store, &here, "store", &same)?, Baseline::Found { key, .. } if key == filtered_key));

  Ok(())
}

#[test]
fn a_suite_with_only_filtered_reports_says_so_instead_of_claiming_there_is_none() -> TestResult {
  let (_root, store) = crate::testing::store()?;

  let mut filtered = report("store", 1, vec![measurement("blake3/a", 100.0, 1.0)]);
  filtered.options.filters = vec!["blake3".to_owned()];
  filtered.save(&store)?;

  assert_eq!(
    baseline(&store, &machine(), "store")?,
    Baseline::Missing {
      why: "the earlier store reports ran only some benchmarks, not these".to_owned()
    }
  );

  Ok(())
}

#[test]
fn a_report_from_another_machine_or_profile_is_not_compared_and_the_reason_is_given() -> TestResult {
  let (_root, store) = crate::testing::store()?;

  let mut debug_build = report("store", 1, vec![measurement("a/b", 900.0, 1.0)]);
  debug_build.machine.profile = crate::machine::Profile::Debug;
  debug_build.save(&store)?;

  let mut other_machine = report("store", 2, vec![measurement("a/b", 50.0, 1.0)]);
  other_machine.machine.cpu = "Xeon".to_owned();
  other_machine.machine.logical_cores = 64;
  other_machine.save(&store)?;

  // The newest mismatch is the one explained.
  assert_eq!(
    baseline(&store, &machine(), "store")?,
    Baseline::Missing {
      why: "the last store report does not compare: it was measured on another machine (Xeon, 64 cores)".to_owned()
    }
  );

  Ok(())
}

#[test]
fn another_tool_moving_bench_latest_neither_cuts_the_chain_nor_loses_the_history() -> TestResult {
  let (_root, store) = crate::testing::store()?;

  let mut ours = report("store", 1, vec![measurement("a/b", 100.0, 1.0)]);
  let ours_key = ours.save(&store)?.key;

  // Another tool saves its own artifact of the same kind under `bench-latest`, linked to nothing.
  let foreign = Recipe::new(KIND, Producer::built_in("another-tool", "1"));

  let (artifact, _) = store.get_or_create(&foreign, Determinism::Recipe, |dir| {
    std::fs::write(dir.join(REPORT_FILE), br#"{"blake3_one_core_gib_s": 2.5}"#)?;

    Ok(())
  })?;

  store.pin(PIN, &artifact.key())?;

  assert_eq!(Report::load(&store, &artifact.key())?, None);
  assert!(matches!(baseline(&store, &machine(), "store")?, Baseline::Found { key, .. } if key == ours_key));

  // The next report links to ours, not to the foreign one, and takes both pins.
  let mut next = report("store", 2, vec![measurement("a/b", 100.0, 1.0)]);
  let next_key = next.save(&store)?.key;

  assert_eq!(next.previous, Some(ours_key));
  assert_eq!(store.pinned(PIN)?, Some(next_key));
  assert_eq!(store.pinned(HISTORY)?, Some(next_key));

  // Old enough to collect: both reports stay, reached from the history pin.
  let collected = store.gc(GcOptions {
    min_age: std::time::Duration::ZERO,
    apply: true,
    ..GcOptions::default()
  })?;

  assert_eq!(
    Report::load(&store, &ours_key)?,
    Some(Report { previous: None, ..ours })
  );
  assert!(collected.unreachable.contains(&artifact.key()), "{collected:?}");

  Ok(())
}

#[test]
fn reports_saved_at_once_by_many_savers_all_stay_in_one_chain() -> TestResult {
  let (_root, store) = crate::testing::store()?;
  let savers = 8_u64;

  let saved: Vec<Key> = std::thread::scope(|scope| {
    let handles: Vec<_> = (0..savers)
      .map(|index| {
        let store = store.clone();

        scope.spawn(move || report("store", 100 + index, vec![measurement("a/b", 100.0, 1.0)]).save(&store))
      })
      .collect();

    handles
      .into_iter()
      .map(|handle| match handle.join() {
        Ok(result) => result.map(|saved| saved.key).map_err(|error| error.to_string()),
        Err(_) => Err("a saver panicked".to_owned()),
      })
      .collect::<Result<_, _>>()
  })?;

  // Walked back from the pin, the chain holds every report exactly once.
  let mut chain = Vec::new();
  let mut next = store.pinned(HISTORY)?;

  while let Some(key) = next {
    chain.push(key);
    next = Report::load(&store, &key)?.ok_or("a report")?.previous;
  }

  chain.sort_unstable_by_key(Key::to_hex);

  let mut expected = saved;
  expected.sort_unstable_by_key(Key::to_hex);

  assert_eq!(chain, expected);

  Ok(())
}

#[test]
fn a_report_in_another_format_or_a_key_the_store_lacks_reads_as_nothing() -> TestResult {
  let (_root, store) = crate::testing::store()?;

  let mut newer = report("store", 1, vec![measurement("a/b", 100.0, 1.0)]);
  newer.format = FORMAT + 1;

  let saved = newer.save(&store)?;

  assert_eq!(
    Report::load(&store, &saved.key)?,
    None,
    "a later format is not guessed at"
  );

  let absent = Key::from(blake3::hash(b"never published"));
  assert_eq!(Report::load(&store, &absent)?, None);

  Ok(())
}

#[test]
fn a_difference_keeps_its_sign_and_never_wraps() {
  assert_eq!(difference(10, 4), 6);
  assert_eq!(difference(4, 10), -6);
  assert_eq!(difference(7, 7), 0);
  assert_eq!(difference(u64::MAX, 0), i64::MAX);
  assert_eq!(difference(0, u64::MAX), -i64::MAX);
}

/// A measurement of `a/b` that counted `count` operations of `what`, give or take `range`.
fn counting(what: &str, count: u64, range: u64) -> Measurement {
  Measurement {
    ops: Some(crate::measure::Ops {
      what: what.to_owned(),
      count,
      range,
    }),
    ..measurement("a/b", 100.0, 0.0)
  }
}

#[test]
fn a_change_in_ops_is_reported_beyond_the_ranges_and_only_for_the_same_unit() {
  let change = |before: Measurement, now: Measurement| compared(before, now).map(|delta| delta.ops);

  assert_eq!(
    change(counting("tier calls", 66, 0), counting("tier calls", 69, 0)),
    Some(Some(3))
  );
  assert_eq!(
    change(counting("tier calls", 66, 0), counting("tier calls", 60, 0)),
    Some(Some(-6))
  );
  assert_eq!(
    change(counting("tier calls", 66, 0), counting("tier calls", 66, 0)),
    Some(Some(0))
  );

  // Within the two ranges added up (2 + 1) a change is no change; beyond them it is.
  assert_eq!(
    change(counting("tier calls", 10, 2), counting("tier calls", 13, 1)),
    Some(Some(0))
  );
  assert_eq!(
    change(counting("tier calls", 10, 2), counting("tier calls", 14, 1)),
    Some(Some(4))
  );

  // Another unit, or no count on one side, says nothing.
  assert_eq!(
    change(counting("tier calls", 66, 0), counting("requests", 66, 0)),
    Some(None)
  );
  assert_eq!(
    change(counting("tier calls", 66, 0), measurement("a/b", 100.0, 0.0)),
    Some(None)
  );
  assert_eq!(
    change(measurement("a/b", 100.0, 0.0), counting("tier calls", 66, 0)),
    Some(None)
  );
}

#[test]
fn a_report_without_ops_serialises_as_before_and_an_old_report_loads() -> TestResult {
  let plain = report("store", 1, vec![measurement("a/b", 100.0, 1.0)]);
  let json = serde_json::to_string(&plain.measurements[0])?;

  assert_eq!(
    json,
    concat!(
      r#"{"name":"a/b","time":{"samples":20,"min_ns":99.0,"median_ns":100.0,"mean_ns":100.0,"mad_ns":1.0},"#,
      r#""iterations":4,"throughput":{"bytes":1048576},"#,
      r#""heap":{"peak_bytes":4096,"allocations":3,"allocated_bytes":8192},"#,
      r#""heap_range":{"peak_bytes":0,"allocations":0,"allocated_bytes":0},"process":null}"#
    )
  );

  // An old report has no `ops` key at all, and loads with none.
  let loaded: Measurement = serde_json::from_str(&json)?;

  assert_eq!(loaded, plain.measurements[0]);

  // A delta with no count says nothing of one either.
  let delta = compared(measurement("a/b", 100.0, 0.0), measurement("a/b", 100.0, 0.0)).ok_or("compared")?;

  assert!(!serde_json::to_string(&delta)?.contains("ops"));

  // And one that counts writes the key.
  assert!(
    serde_json::to_string(&counting("tier calls", 3, 0))?
      .contains(r#""ops":{"what":"tier calls","count":3,"range":0}"#)
  );

  Ok(())
}
