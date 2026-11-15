//! Tests of the report's verdict, table and JSON.

use super::*;

/// An entry with the given outcome and verdict.
fn entry(key: &str, outcome: Outcome, verdict: Verdict) -> Entry {
  Entry {
    key: key.to_owned(),
    outcome,
    verdict,
    wall_secs: 1.5,
    max_rss_bytes: 100 * MIB,
    budget_rss_mib: 64,
    budget_wall_secs: 10,
    threads: 2,
    calibrated: true,
  }
}

/// A report of `entries`.
fn report(entries: Vec<Entry>, update_budgets: bool) -> Report {
  Report {
    memory_bytes: 8 << 30,
    memory_fraction: 0.6,
    max_running: 2,
    update_budgets,
    entries,
  }
}

#[test]
fn passed_cached_and_slow_binaries_succeed() {
  let report = report(
    vec![
      entry("a:lib", Outcome::Passed, Verdict::Within),
      entry("b:lib", Outcome::Cached, Verdict::Within),
      entry("c:lib", Outcome::Passed, Verdict::Slow),
    ],
    false,
  );

  assert!(report.success());
}

#[test]
fn a_failed_binary_or_a_memory_overrun_fails_the_run() {
  assert!(!report(vec![entry("a:lib", Outcome::Failed, Verdict::Within)], false).success());
  assert!(!report(vec![entry("a:lib", Outcome::Passed, Verdict::OverMemory)], false).success());
}

#[test]
fn rewriting_budgets_forgives_the_memory_verdict_but_not_a_failure() {
  assert!(report(vec![entry("a:lib", Outcome::Passed, Verdict::OverMemory)], true).success());
  assert!(!report(vec![entry("a:lib", Outcome::Failed, Verdict::Within)], true).success());
}

#[test]
fn the_table_names_each_binary_and_explains_an_overrun() {
  let table = report(
    vec![
      entry("the-store:npy", Outcome::Passed, Verdict::OverMemory),
      entry("the-ir:lib", Outcome::Cached, Verdict::Within),
    ],
    false,
  )
  .table();

  assert!(table.contains("the-store:npy"));
  assert!(table.contains("OVER MEMORY BUDGET"));
  assert!(table.contains("cached"));
  assert!(table.contains("peaked at 100.0 MiB against a budget of 64 MiB"));
  assert!(table.contains("--update-budgets"));
  assert!(table.contains("2 binaries: 1 passed, 1 cached, 0 failed, 0 timed out"));
}

#[test]
fn the_json_report_reads_back() -> Result<(), GuardError> {
  let dir = tempfile::tempdir().map_err(io_at("a temporary folder"))?;
  let path = dir.path().join("deeper/report.json");
  let original = report(vec![entry("a:lib", Outcome::Passed, Verdict::Slow)], false);

  original.write_json(&path)?;

  let text = std::fs::read_to_string(&path).map_err(io_at(path.display()))?;

  assert_eq!(serde_json::from_str::<Report>(&text).ok(), Some(original));
  assert!(text.contains("\"verdict\": \"slow\""));

  Ok(())
}

#[test]
fn a_timeout_fails_the_run_and_a_grown_uncalibrated_budget_only_warns() {
  assert!(!report(vec![entry("a:lib", Outcome::TimedOut, Verdict::Within)], false).success());
  assert!(!report(vec![entry("a:lib", Outcome::TimedOut, Verdict::Within)], true).success());

  let grown = report(vec![entry("a:lib", Outcome::Passed, Verdict::Grew)], false);

  assert!(grown.success());
  assert!(grown.table().contains("not measured on this operating system"));
}

#[test]
fn an_overrun_names_the_limit_that_applied() {
  let mut loose = entry("a:lib", Outcome::Passed, Verdict::OverMemory);

  loose.calibrated = false;
  loose.max_rss_bytes = 500 * MIB;

  // 2 x 64 + 128 = 256 MiB.
  assert!(report(vec![loose], false).table().contains("limit 256.0 MiB"));
}
