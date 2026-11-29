//! Tests of the printed table, its figures and the JSON form.

use the::store::Key;

use super::*;
use crate::process::ProcessUsage;
use crate::report::{Saved, compare};
use crate::testing::{TestResult, measurement, report};

/// A run of `current` compared with `previous` and saved under a made-up key.
fn compared_run(previous: Report, current: Report) -> Run {
  let deltas = compare(&previous, &current);

  Run {
    report: current,
    baseline: Baseline::Found {
      key: Key::from_bytes([0x9f; 32]),
      report: Box::new(previous),
    },
    deltas,
    record: Record::Saved(Saved {
      key: Key::from_bytes([0xab; 32]),
      path: "/elsewhere/store/objects/ab/abab/report.json".into(),
    }),
    notes: Vec::new(),
  }
}

/// A run that was neither compared nor saved.
fn lone_run(current: Report) -> Run {
  Run {
    report: current,
    baseline: Baseline::Missing {
      why: "there is no earlier store report".to_owned(),
    },
    deltas: Vec::new(),
    record: Record::NotSaved {
      why: "--no-save was given".to_owned(),
    },
    notes: Vec::new(),
  }
}

#[test]
fn times_read_in_the_unit_that_fits_with_three_or_four_digits() {
  assert_eq!(time(118.2e6), "118.2 ms");
  assert_eq!(time(9.8e6), "9.80 ms");
  assert_eq!(time(1234.0), "1.23 µs");
  assert_eq!(time(850.0), "850.0 ns");
  assert_eq!(time(0.42), "0.42 ns");
  assert_eq!(time(2.5e9), "2.50 s");
  assert_eq!(time(90e9), "90.0 s", "seconds are the largest unit");
}

#[test]
fn sizes_read_in_binary_units() {
  assert_eq!(bytes(0), "0 B");
  assert_eq!(bytes(1023), "1023 B");
  assert_eq!(bytes(1024), "1.0 KiB");
  assert_eq!(bytes(17_600), "17.2 KiB");
  assert_eq!(bytes(1_258_291), "1.2 MiB");
  assert_eq!(bytes(24 << 30), "24.0 GiB");
  assert_eq!(bytes(3 << 40), "3.0 TiB");
}

#[test]
fn rates_divide_the_amount_by_the_median_time() {
  // 64 MiB in 30 ms.
  assert_eq!(rate(Throughput::Bytes(64 << 20), 30e6), "2.08 GiB/s");
  assert_eq!(rate(Throughput::Bytes(17_600), 10e6), "1.68 MiB/s");
  assert_eq!(rate(Throughput::Bytes(100), 1e9), "100.0 B/s");

  // 12 files in 40 µs, 256 artifacts in a second.
  assert_eq!(rate(Throughput::Items(12), 40e3), "300.0 K items/s");
  assert_eq!(rate(Throughput::Items(256), 1e9), "256.0 items/s");
  assert_eq!(rate(Throughput::Items(5_000_000), 1e9), "5.00 M items/s");
}

#[test]
fn counts_get_a_comma_every_three_digits() {
  for (count_of, text) in [
    (0, "0"),
    (212, "212"),
    (1000, "1,000"),
    (17_425, "17,425"),
    (1_234_567, "1,234,567"),
  ] {
    assert_eq!(count(count_of), text);
  }
}

#[test]
fn dates_are_utc_calendar_days() {
  assert_eq!(date(0), "1970-01-01");
  assert_eq!(date(86_399_999), "1970-01-01", "the last millisecond of the day");
  assert_eq!(date(86_400_000), "1970-01-02");

  // Seconds from `date -u`: a leap day, the day after it, a year's last day, and a century that is no leap year.
  assert_eq!(date(1_794_268_800_000), "2026-11-10");
  assert_eq!(date(951_868_799_000), "2000-02-29");
  assert_eq!(date(951_868_800_000), "2000-03-01");
  assert_eq!(date(1_735_646_400_000), "2024-12-31");
  assert_eq!(date(4_107_542_400_000), "2100-03-01");
}

#[test]
fn the_comparison_cell_gives_the_verdict_then_any_heap_change() {
  let delta = |change: f64, verdict, peak_bytes, allocations| Delta {
    name: "a/b".to_owned(),
    change,
    noise: 0.03,
    verdict,
    peak_bytes,
    allocations,
    ops: None,
  };

  assert_eq!(
    versus(Some(&delta(0.01, Verdict::Same, Some(0), Some(0))), true),
    "same"
  );

  assert_eq!(
    versus(Some(&delta(-0.123, Verdict::Faster, None, None)), true),
    "12% faster"
  );

  assert_eq!(
    versus(Some(&delta(0.085, Verdict::Slower, Some(0), Some(0))), true),
    "8.5% slower"
  );

  assert_eq!(
    versus(Some(&delta(1.5, Verdict::Slower, None, None)), true),
    "150% slower"
  );

  assert_eq!(
    versus(Some(&delta(0.0, Verdict::Same, Some(4096), Some(-3))), true),
    "same; heap +4.0 KiB; allocations -3"
  );

  assert_eq!(
    versus(Some(&delta(-0.5, Verdict::Faster, Some(-1_048_576), Some(0))), true),
    "50% faster; heap -1.0 MiB"
  );

  assert_eq!(
    versus(None, true),
    "new",
    "the previous report does not have the benchmark"
  );

  assert_eq!(versus(None, false), "-", "there is no previous report");
}

#[test]
fn the_table_has_a_machine_line_a_header_and_one_aligned_row_per_benchmark() {
  let previous = report(
    "store",
    1_794_268_800_000,
    vec![
      measurement("blake3/one-core", 118.2e6, 0.5e6),
      measurement("publish/12x1MiB/plain", 11e6, 0.1e6),
    ],
  );

  let current = report(
    "store",
    1_794_355_200_000,
    vec![
      measurement("blake3/one-core", 118.0e6, 0.5e6),
      measurement("publish/12x1MiB/plain", 9.68e6, 0.3e6),
      measurement("verify/hashed", 60e6, 1e6),
    ],
  );

  let table = render(&compared_run(previous, current));
  let lines: Vec<&str> = table.lines().collect();

  assert_eq!(
    lines[0],
    "store  machine: macos aarch64 · Apple M5 · 10 cores · 24.0 GiB · release · the 0.1.0"
  );

  assert_eq!(
    &lines[1..5],
    [
      "benchmark               time (median)   spread   throughput    peak heap   allocations   vs previous",
      "blake3/one-core         118.0 ms        ±0.4%    8.47 MiB/s    4.0 KiB     3             same",
      "publish/12x1MiB/plain   9.68 ms         ±3.1%    103.3 MiB/s   4.0 KiB     3             12% faster",
      "verify/hashed           60.0 ms         ±1.7%    16.7 MiB/s    4.0 KiB     3             new",
    ]
  );

  assert_eq!(lines[5], "", "a blank line parts the rows from the legend");
  assert!(table.contains("Memory-mapped files are not heap and are not counted."));
  assert!(!table.contains("n/a"), "every row has heap figures");
  assert!(!table.contains("max RSS"), "no process benchmark, no process columns");

  assert_eq!(
    lines.last().copied(),
    Some(
      "saved: /elsewhere/store/objects/ab/abab/report.json (pinned bench-latest); previous: 9f9f9f9f9f9f... (2026-11-10)"
    )
  );

  assert!(table.ends_with('\n'));
}

#[test]
fn the_machine_line_names_the_accelerator_after_the_cores_and_only_when_there_is_one() {
  let cpu = crate::testing::machine();
  let mut gpu = cpu.clone();
  gpu.accelerator = Some(crate::machine::Accelerator {
    backend: the::compute::Backend::Metal,
    name: "Apple M5".to_owned(),
    memory_bytes: 0,
    driver: None,
  });

  assert_eq!(
    headline(&cpu),
    "macos aarch64 · Apple M5 · 10 cores · 24.0 GiB · release · the 0.1.0",
    "a report without a device prints the line it always did"
  );
  assert_eq!(
    headline(&gpu),
    "macos aarch64 · Apple M5 · 10 cores · metal Apple M5 · 24.0 GiB · release · the 0.1.0"
  );
}

#[test]
fn what_changed_since_the_previous_report_follows_its_date() {
  let previous = report("store", 1_794_268_800_000, vec![measurement("a/b", 100.0, 1.0)]);
  let mut current = report("store", 1_794_355_200_000, vec![measurement("a/b", 100.0, 1.0)]);

  current.machine.commit = "fedcba9876543210".to_owned();
  current.machine.lock = "b".repeat(64);

  let table = render(&compared_run(previous, current));

  assert!(
    table.ends_with(
      "previous: 9f9f9f9f9f9f... (2026-11-10), since then: commit 0123456 -> fedcba9, dependencies changed\n"
    ),
    "{table}"
  );
}

#[test]
fn a_run_without_a_previous_report_or_a_save_says_why() {
  let run = lone_run(report("store", 1, vec![measurement("a/b", 1500.0, 0.0)]));
  let table = render(&run);

  assert!(table.contains("a/b         1.50 µs"), "{table}");

  assert!(
    table.lines().nth(2).is_some_and(|row| row.ends_with("   -")),
    "nothing to compare with: {table}"
  );

  assert!(
    table.ends_with("not saved: --no-save was given; not compared: there is no earlier store report\n"),
    "{table}"
  );
}

#[test]
fn a_quick_run_gives_its_one_reason_once() {
  let quick = "a quick run is not a measurement".to_owned();

  let run = Run {
    baseline: Baseline::Missing { why: quick.clone() },
    record: Record::NotSaved { why: quick },
    ..lone_run(report("store", 1, vec![measurement("a/b", 1500.0, 0.0)]))
  };

  assert!(
    render(&run).ends_with("not saved or compared: a quick run is not a measurement\n"),
    "{}",
    render(&run)
  );
}

#[test]
fn a_single_run_has_no_spread_and_a_process_without_the_allocator_has_no_heap_figures() {
  let single = Measurement {
    time: crate::measure::one_sample(2e6),
    throughput: None,
    heap: None,
    ..measurement("quick/one", 2e6, 0.0)
  };

  let table = render(&lone_run(report("store", 1, vec![single])));
  let row = table.lines().nth(2).unwrap_or_default();

  assert_eq!(
    row,
    "quick/one   2.00 ms         -        -            n/a         n/a           -"
  );

  assert!(table.contains("n/a: this process does not use the counting allocator."));
}

#[test]
fn a_process_benchmark_adds_the_max_rss_and_cpu_time_columns() {
  let whole = Measurement {
    process: Some(ProcessUsage {
      max_rss_bytes: 3 << 30,
      user_ns: 40_000_000_000,
      system_ns: 2_500_000_000,
      block_reads: 0,
    }),
    ..measurement("corpus/build", 12e9, 0.0)
  };

  let table = render(&lone_run(report(
    "corpus",
    1,
    vec![whole, measurement("corpus/other", 1e6, 0.0)],
  )));

  let lines: Vec<&str> = table.lines().collect();

  assert!(
    lines[1].contains("allocations   max RSS   cpu time   vs previous"),
    "{table}"
  );

  assert!(lines[2].contains("3.0 GiB   42.5 s"), "{table}");

  assert!(
    lines[3].contains("3             -         -          -"),
    "an in-process row has no figure there: {table}"
  );

  assert!(table.contains("max RSS: the most memory the benchmark's own timed child process had resident"));
}

#[test]
fn notes_from_the_suite_come_before_the_legend() {
  let mut run = lone_run(report("ingest", 1, vec![measurement("a/b", 100.0, 0.0)]));
  run.notes.push("ingest: 3 source files".to_owned());

  let table = render(&run);
  let note = table.find("ingest: 3 source files").unwrap_or(usize::MAX);
  let legend = table.find("time: median").unwrap_or(0);

  assert!(note < legend, "{table}");
}

#[test]
fn notes_are_a_block_of_their_own_with_a_blank_line_on_either_side() {
  let mut run = lone_run(report("formats", 1, vec![measurement("a/b", 100.0, 0.0)]));
  let plain = render(&run);

  run.notes.push("first note".to_owned());
  run.notes.push("second note".to_owned());

  let table = render(&run);

  assert!(table.contains("\n\nfirst note\nsecond note\n\ntime: median"), "{table}");
  assert!(plain.contains("\n\ntime: median"), "{plain}");

  assert!(
    !plain.contains("\n\n\n"),
    "a run without notes has no second blank line: {plain}"
  );
}

#[test]
fn the_json_form_is_the_report_with_its_record_and_its_comparison() -> TestResult {
  let previous = report("store", 1, vec![measurement("a/b", 200.0, 0.0)]);
  let current = report("store", 2, vec![measurement("a/b", 100.0, 0.0)]);
  let run = compared_run(previous, current);

  let value: serde_json::Value = serde_json::from_str(&json(&run)?)?;

  assert_eq!(value["suite"], "store");
  assert_eq!(value["format"], 1);
  assert_eq!(value["machine"]["cpu"], "Apple M5");
  assert_eq!(value["measurements"][0]["name"], "a/b");
  assert_eq!(value["measurements"][0]["time"]["median_ns"], 100.0);
  assert_eq!(value["measurements"][0]["throughput"]["bytes"], 1 << 20);
  assert_eq!(value["measurements"][0]["heap"]["peak_bytes"], 4096);
  assert_eq!(value["record"]["saved"]["key"], "ab".repeat(32));
  assert_eq!(value["compared_with"], "9f".repeat(32));
  assert_eq!(value["comparison"][0]["verdict"], "faster");
  assert_eq!(value["comparison"][0]["change"], -0.5);

  // The report's own fields read back as the report.
  let back: Report = serde_json::from_value(value)?;
  assert_eq!(back, run.report);

  Ok(())
}

#[test]
fn a_run_that_measured_nothing_prints_only_its_notes() {
  let skipped = Run {
    notes: vec!["corpus: skipped: give --corpus <id> to build a dataset from its source folder.".to_owned()],
    ..lone_run(report("corpus", 1, Vec::new()))
  };

  assert_eq!(
    render(&skipped),
    "corpus: skipped: give --corpus <id> to build a dataset from its source folder.\n"
  );

  let silent = lone_run(report("corpus", 1, Vec::new()));

  assert_eq!(render(&silent), "corpus: nothing was measured.\n");
}

#[test]
fn a_heap_figure_that_moved_over_the_counted_runs_shows_its_span() {
  let parallel = Measurement {
    heap_range: Some(Heap {
      peak_bytes: 4096,
      allocations: 2,
      allocated_bytes: 0,
    }),
    ..measurement("epochs/build", 1e6, 0.0)
  };

  let table = render(&lone_run(report("view", 1, vec![parallel])));
  let row = table.lines().nth(2).unwrap_or_default();

  assert!(row.contains("4.0 KiB to 8.0 KiB   3 to 5"), "{table}");
  assert!(
    table.contains("`a to b`: the figure moved over the counted runs"),
    "{table}"
  );

  let exact = render(&lone_run(report("view", 1, vec![measurement("a/b", 1e6, 0.0)])));
  assert!(!exact.contains("`a to b`"), "{exact}");
}

#[test]
fn a_change_too_few_samples_can_judge_is_shown_but_not_called_faster_or_slower() {
  let delta = Delta {
    name: "corpus/build".to_owned(),
    change: 0.125,
    noise: 0.03,
    verdict: Verdict::NotJudged,
    peak_bytes: Some(0),
    allocations: Some(0),
    ops: None,
  };

  assert_eq!(versus(Some(&delta), true), "+12% (too few samples: not judged)");
}

/// A measurement of `name` that counted `count` operations of `what`, give or take `range`.
fn counting(name: &str, what: &str, count: u64, range: u64) -> Measurement {
  Measurement {
    ops: Some(crate::measure::Ops {
      what: what.to_owned(),
      count,
      range,
    }),
    ..measurement(name, 1e6, 0.0)
  }
}

#[test]
fn the_ops_column_shows_only_when_a_row_has_ops() {
  let without = render(&lone_run(report("store", 1, vec![measurement("a/plain", 1e6, 0.0)])));

  assert!(!without.contains("ops"), "{without}");

  let rows = vec![
    counting("a/exact", "tier calls", 66, 0),
    counting("a/varies", "tier calls", 3, 2),
    measurement("a/plain", 1e6, 0.0),
  ];

  let with = render(&lone_run(report("store", 1, rows)));
  let lines: Vec<&str> = with.lines().collect();

  assert!(lines[1].contains("allocations   ops   "), "{with}");
  assert!(lines[2].contains("66 tier calls"), "{with}");
  assert!(lines[3].contains("3 to 5 tier calls"), "{with}");
  assert!(lines[4].contains("   -   "), "{with}");
  assert!(
    with.contains("ops: what one iteration asked of a counted probe, exact"),
    "{with}"
  );
}

#[test]
fn the_comparison_cell_names_the_unit_of_an_ops_change() {
  let delta = |ops| Delta {
    name: "a/b".to_owned(),
    change: 0.0,
    noise: 0.03,
    verdict: Verdict::Same,
    peak_bytes: Some(0),
    allocations: Some(0),
    ops,
  };

  let now = counting("a/b", "tier calls", 69, 0);

  assert_eq!(comparison(&now, Some(&delta(Some(3))), true), "same; tier calls +3");
  assert_eq!(
    comparison(&now, Some(&delta(Some(-1_204))), true),
    "same; tier calls -1,204"
  );
  assert_eq!(
    comparison(&now, Some(&delta(Some(0))), true),
    "same",
    "no change beyond the ranges"
  );
  assert_eq!(comparison(&now, Some(&delta(None)), true), "same", "nothing to compare");
  assert_eq!(
    comparison(&measurement("a/b", 1e6, 0.0), Some(&delta(Some(3))), true),
    "same"
  );
  assert_eq!(comparison(&now, None, true), "new");
}
