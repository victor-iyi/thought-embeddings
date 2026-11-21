//! `testguard run` end to end: budgets, the result cache, thread counts and the kill limit.

use std::path::Path;
use std::process::Command;

use testguard::budgets::Budgets;
use testguard::report::Outcome;

use crate::fixture::{
  PROBE, command, entry_of, guard, guard_at, manifest, own_target, probe, scratch, shared_target, text, tracked_tree,
};

#[test]
fn the_fixture_binary_is_found_run_and_measured() {
  let dir = scratch("measured");
  let budgets = dir.join("budgets.toml");

  let (output, report) = guard(&dir, &["--budgets", text(&budgets)], &[("FIXTURE_ALLOC_MIB", "48")]);

  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
  assert!(report.success());

  let entry = probe(&report);

  assert_eq!(entry.outcome, Outcome::Passed);
  assert!(
    entry.max_rss_bytes >= 48 << 20,
    "the 48 MiB the test wrote are resident: {}",
    entry.max_rss_bytes
  );
  assert!(entry.wall_secs > 0.0);
  assert!(
    String::from_utf8_lossy(&output.stdout).contains(PROBE),
    "the table names the binary"
  );
}

#[test]
fn a_failing_test_fails_the_run_and_shows_its_output() {
  let dir = scratch("failing");

  let (output, report) = guard(&dir, &[], &[("FIXTURE_FAIL", "1")]);

  assert!(!output.status.success());
  assert_eq!(probe(&report).outcome, Outcome::Failed);
  assert!(String::from_utf8_lossy(&output.stderr).contains("the probe was told to fail"));
}

/// The budgets-file section of the operating system the tests run on.
fn own_section() -> &'static str {
  if cfg!(target_os = "macos") { "macos" } else { "linux" }
}

#[test]
fn a_binary_over_its_memory_budget_fails_the_run_and_names_it() {
  let dir = scratch("over");
  let budgets = dir.join("budgets.toml");

  // In the section of this system, so the budget is calibrated and the strict limit applies.
  std::fs::write(
    &budgets,
    format!("[{}.binary.\"{PROBE}\"]\nrss_mib = 1\nwall_secs = 60\n", own_section()),
  )
  .expect("budgets");

  let (output, report) = guard(&dir, &["--budgets", text(&budgets)], &[("FIXTURE_ALLOC_MIB", "120")]);

  assert!(!output.status.success());
  assert!(!report.success());

  let table = String::from_utf8_lossy(&output.stdout);

  assert!(table.contains("OVER MEMORY BUDGET"));
  assert!(table.contains(PROBE));
  assert!(table.contains("--update-budgets"));
}

#[test]
fn a_budget_not_measured_on_this_system_only_warns_until_twice_its_size() {
  let dir = scratch("grew");
  let budgets = dir.join("budgets.toml");

  // 1 MiB in the shared list: strict limit 65 MiB, loose limit 130 MiB; the probe peaks near 100.
  std::fs::write(&budgets, format!("[binary.\"{PROBE}\"]\nrss_mib = 1\nwall_secs = 60\n")).expect("budgets");

  let (output, report) = guard(&dir, &["--budgets", text(&budgets)], &[("FIXTURE_ALLOC_MIB", "100")]);

  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
  assert_eq!(probe(&report).verdict, testguard::budgets::Verdict::Grew);
  assert!(!probe(&report).calibrated);
  assert!(String::from_utf8_lossy(&output.stdout).contains("GREW"));

  let (output, report) = guard(&dir, &["--budgets", text(&budgets)], &[("FIXTURE_ALLOC_MIB", "160")]);

  assert!(!output.status.success(), "past the loose limit it fails");
  assert_eq!(probe(&report).verdict, testguard::budgets::Verdict::OverMemory);
}

#[test]
fn update_budgets_writes_headroom_over_the_measurement_and_keeps_other_entries() {
  let dir = scratch("update");
  let budgets = dir.join("budgets.toml");

  std::fs::write(&budgets, "[binary.\"other:lib\"]\nrss_mib = 9\nwall_secs = 9\n").expect("budgets");

  let (output, report) = guard(
    &dir,
    &["--budgets", text(&budgets), "--update-budgets"],
    &[("FIXTURE_ALLOC_MIB", "48")],
  );

  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

  let written = Budgets::load(&budgets).expect("the budgets file reads");
  let measured_mib = probe(&report).max_rss_bytes >> 20;

  assert!(
    written.get(PROBE).rss_mib >= measured_mib * 3 / 2,
    "the budget is at least 1.5 x the peak"
  );
  assert_eq!(
    written.get("other:lib").rss_mib,
    9,
    "an entry this run did not measure is kept"
  );
}

#[test]
fn a_passed_binary_is_skipped_until_a_tracked_non_rust_file_changes() {
  let dir = scratch("cached");
  let root = tracked_tree(&dir);
  let cache = dir.join("cache");
  let options = ["--cache", text(&cache), "--root", text(&root)];

  let (_, first) = guard(&dir, &options, &[]);

  assert_eq!(probe(&first).outcome, Outcome::Passed);

  let (_, second) = guard(&dir, &options, &[]);

  assert_eq!(probe(&second).outcome, Outcome::Cached, "nothing changed");

  std::fs::write(root.join("fixture.toml"), "value = 2\n").expect("the tracked file changes");

  let (_, third) = guard(&dir, &options, &[]);

  assert_eq!(
    probe(&third).outcome,
    Outcome::Passed,
    "a tracked data file changed, so the binary runs again"
  );

  let (_, fourth) = guard(&dir, &options, &[("FIXTURE_ALLOC_MIB", "1")]);

  assert_eq!(
    probe(&fourth).outcome,
    Outcome::Cached,
    "a variable outside THE_, RUST_ and PROPTEST_ stays out of the key"
  );
}

#[test]
fn a_thread_count_is_given_to_libtest_and_rayon() {
  let dir = scratch("threads");

  let (_, one) = guard(&dir, &["--threads", "1"], &[("FIXTURE_EXPECT_THREADS", "1")]);

  assert_eq!(probe(&one).outcome, Outcome::Passed);
  assert_eq!(probe(&one).threads, 1);

  let (output, three) = guard(&dir, &["--threads", "3"], &[("FIXTURE_EXPECT_THREADS", "1")]);

  assert!(!output.status.success());
  assert_eq!(
    probe(&three).outcome,
    Outcome::Failed,
    "the probe saw 3, not the 1 it expected"
  );
}

#[test]
fn the_measure_subcommand_prints_one_json_line_and_keeps_the_programs_output_off_stdout() {
  let output = Command::new(env!("CARGO_BIN_EXE_testguard"))
    .args(["measure", "--", "/bin/sh", "-c", "echo hello; exit 4"])
    .output()
    .expect("testguard measure runs");

  let stdout = String::from_utf8_lossy(&output.stdout);
  let stderr = String::from_utf8_lossy(&output.stderr);

  assert_eq!(stdout.lines().count(), 1, "only the result line: {stdout}");
  assert!(stdout.contains("\"exit_code\":4"));
  assert!(stderr.contains("hello"), "the program's output went to stderr");
}

#[test]
fn a_binary_past_its_kill_limit_is_killed_and_named_while_the_others_finish() {
  let dir = scratch("timeout");
  let started = std::time::Instant::now();

  let (output, report) = guard(&dir, &["--timeout-secs", "3"], &[("FIXTURE_HANG", "1")]);

  assert!(!output.status.success());
  assert!(!report.success());
  assert_eq!(entry_of(&report, "guard-fixture:hang").outcome, Outcome::TimedOut);
  assert_eq!(probe(&report).outcome, Outcome::Passed, "the others still ran");

  let stderr = String::from_utf8_lossy(&output.stderr);

  assert!(
    stderr.contains("start: guard-fixture:hang"),
    "a start line names every binary: {stderr}"
  );
  assert!(
    stderr.contains("TIMEOUT: guard-fixture:hang"),
    "the hung binary is named: {stderr}"
  );
  assert!(
    started.elapsed().as_secs() < 300,
    "the ten-minute sleep did not hold the run: {:?}",
    started.elapsed()
  );
  assert!(String::from_utf8_lossy(&output.stdout).contains("TIMEOUT"));
}

#[test]
fn a_pass_is_cached_the_moment_its_binary_ends_even_if_the_run_never_finishes() {
  use std::os::unix::process::CommandExt as _;

  let dir = scratch("incremental");
  let root = tracked_tree(&dir);
  let cache = dir.join("cache");
  let budgets = dir.join("budgets.toml");

  // The scheduler starts the longest time budgets first. Budgets above the hang's default put both quick binaries
  // ahead of it, so the probe runs even on a runner with room for one binary at a time.
  std::fs::write(
    &budgets,
    format!(
      "[binary.\"{PROBE}\"]\nrss_mib = 64\nwall_secs = 900\n\n\
       [binary.\"guard-fixture:bin/guard-fixture\"]\nrss_mib = 64\nwall_secs = 900\n"
    ),
  )
  .expect("budgets");

  let options = [
    "--cache",
    text(&cache),
    "--root",
    text(&root),
    "--budgets",
    text(&budgets),
  ];

  // The hang keeps the run going; the probe passes in a moment. The whole group is killed once the partial report
  // names the probe, not at the first cache entry: the fixture's other quick binary may finish first. Testguard
  // caches a pass before it rewrites the report.
  let report_path = dir.join("partial.json");
  let mut run = command(
    &manifest(),
    &own_target(&dir),
    &report_path,
    &options,
    &[("FIXTURE_HANG", "1")],
  )
  .process_group(0)
  .stdout(std::process::Stdio::null())
  .stderr(std::process::Stdio::null())
  .spawn()
  .expect("testguard starts");

  // Inside the smallest kill limit an outer testguard gives this binary, so a stall fails here, with its reason.
  let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);

  // Kept as read while the run was going: a rewrite the kill cuts short must not stand in for it.
  let partial = loop {
    if let Ok(text) = std::fs::read_to_string(&report_path)
      && text.contains(PROBE)
    {
      break text;
    }

    assert!(
      std::time::Instant::now() < deadline,
      "the partial report never named the probe while the run was going"
    );
    assert!(
      run.try_wait().expect("status").is_none(),
      "the run ended before it was killed"
    );

    std::thread::sleep(std::time::Duration::from_millis(100));
  };

  let group = nix::unistd::Pid::from_raw(i32::try_from(run.id()).expect("a pid"));

  nix::sys::signal::killpg(group, nix::sys::signal::Signal::SIGKILL).expect("the group is killed");
  run.wait().expect("the run is reaped");

  assert!(
    std::fs::read_dir(&cache).map_or(0, Iterator::count) > 0,
    "the cache holds the passes written before the kill: {partial}"
  );

  let (_, second) = guard(&dir, &options, &[]);

  assert_eq!(
    probe(&second).outcome,
    Outcome::Cached,
    "the pass survived the killed run"
  );
  assert_eq!(entry_of(&second, "guard-fixture:hang").outcome, Outcome::Passed);
}

#[test]
fn a_rebuilt_program_the_tests_could_start_runs_every_binary_again() {
  let dir = scratch("programs");
  let package = dir.join("package");

  std::fs::create_dir_all(package.join("src")).expect("the package folder");
  std::fs::create_dir_all(package.join("tests")).expect("the tests folder");

  let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixture");

  for file in ["Cargo.toml", "Cargo.lock", "tests/probe.rs", "src/main.rs"] {
    std::fs::copy(source.join(file), package.join(file)).expect("a fixture file is copied");
  }

  let root = tracked_tree(&dir);
  let cache = dir.join("cache");
  let options = ["--cache", text(&cache), "--root", text(&root)];
  let manifest = package.join("Cargo.toml");

  let (_, first) = guard_at(&manifest, &dir.join("target"), &dir, &options, &[]);

  assert_eq!(probe(&first).outcome, Outcome::Passed);

  let (_, again) = guard_at(&manifest, &dir.join("target"), &dir, &options, &[]);

  assert_eq!(probe(&again).outcome, Outcome::Cached, "nothing changed");

  // Only the program changes: the probe's own executable is byte for byte the same.
  std::fs::write(package.join("src/main.rs"), "fn main() {\n  println!(\"{}\", 2);\n}\n").expect("the program changes");

  let (_, rebuilt) = guard_at(&manifest, &dir.join("target"), &dir, &options, &[]);

  assert_eq!(
    probe(&rebuilt).outcome,
    Outcome::Passed,
    "a test may start the program, so its new bytes are part of every key"
  );
}

#[test]
fn a_thread_count_of_zero_leaves_the_threads_unpinned() {
  let dir = scratch("unpinned");

  let (_, report) = guard(&dir, &["--threads", "0"], &[]);

  assert_eq!(probe(&report).outcome, Outcome::Passed);
  assert_eq!(probe(&report).threads, 0);
}

#[test]
fn update_budgets_ignores_the_cache_so_every_entry_is_measured() {
  let dir = scratch("update_cache");
  let root = tracked_tree(&dir);
  let cache = dir.join("cache");
  let budgets = dir.join("budgets.toml");
  let options = [
    "--cache",
    text(&cache),
    "--root",
    text(&root),
    "--budgets",
    text(&budgets),
  ];

  let (_, first) = guard(&dir, &options, &[]);

  assert_eq!(probe(&first).outcome, Outcome::Passed);

  let mut with_update = options.to_vec();

  with_update.push("--update-budgets");

  let (_, second) = guard(&dir, &with_update, &[]);

  assert_eq!(probe(&second).outcome, Outcome::Passed, "measured again, not skipped");
  assert!(Budgets::load(&budgets).expect("the budgets read").is_explicit(PROBE));
}

#[test]
fn requiring_budgets_names_every_binary_without_one_and_runs_nothing() {
  let dir = scratch("require");
  let budgets = dir.join("budgets.toml");

  std::fs::write(
    &budgets,
    format!("[binary.\"{PROBE}\"]\nrss_mib = 500\nwall_secs = 60\n"),
  )
  .expect("budgets");

  let output = command(
    &manifest(),
    &shared_target(),
    &dir.join("r.json"),
    &["--budgets", text(&budgets), "--require-budgets"],
    &[],
  )
  .output()
  .expect("testguard runs");

  let stderr = String::from_utf8_lossy(&output.stderr);

  assert_eq!(output.status.code(), Some(2));
  assert!(stderr.contains("guard-fixture:hang"), "{stderr}");
  assert!(
    !stderr.contains("guard-fixture:probe,"),
    "the probe has an entry: {stderr}"
  );
  assert!(!stderr.contains("start:"), "nothing ran: {stderr}");
}

#[test]
fn a_run_of_ignored_tests_is_never_served_from_the_cache() {
  let dir = scratch("ignored");
  let root = tracked_tree(&dir);
  let cache = dir.join("cache");
  let report = dir.join("report.json");

  let run = || {
    let output = command(
      &manifest(),
      &own_target(&dir),
      &report,
      &["--cache", text(&cache), "--root", text(&root)],
      &[],
    )
    .args(["--", "--include-ignored"])
    .output()
    .expect("testguard runs");

    let body = std::fs::read_to_string(&report).expect("a report");

    (
      output,
      serde_json::from_str::<testguard::report::Report>(&body).expect("the report parses"),
    )
  };

  assert_eq!(probe(&run().1).outcome, Outcome::Passed);
  assert_eq!(
    probe(&run().1).outcome,
    Outcome::Passed,
    "the corpora those tests read are not in the key, so the second run measures again"
  );
}

#[test]
fn a_changed_dotenv_runs_a_passed_binary_again() {
  let dir = scratch("dotenv");
  let root = tracked_tree(&dir);
  let cache = dir.join("cache");
  let options = ["--cache", text(&cache), "--root", text(&root)];

  std::fs::write(root.join(".env"), "THE_DATA=/one\n").expect("the file");

  assert_eq!(probe(&guard(&dir, &options, &[]).1).outcome, Outcome::Passed);
  assert_eq!(probe(&guard(&dir, &options, &[]).1).outcome, Outcome::Cached);

  std::fs::write(root.join(".env"), "THE_DATA=/two\n").expect("the file changes");

  assert_eq!(
    probe(&guard(&dir, &options, &[]).1).outcome,
    Outcome::Passed,
    "the untracked file that fills THE_* variables changed"
  );
}
