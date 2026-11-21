//! Examples and the work counts end to end: one build, one listing, one scheduler, the budget of the example's key.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::fmt::Write as _;
use std::path::Path;
use std::process::Output;

use testguard::budgets::{Budgets, Verdict};
use testguard::report::{Outcome, Report, Work};

use crate::fixture::{PROBE, command, entry_of, manifest, own_target, scratch, text, tracked_tree};

/// The budget key of the fixture's example.
const HELLO: &str = "guard-fixture:example/hello";

/// The budgets-file section of the operating system the tests run on.
fn own_section() -> &'static str {
  if cfg!(target_os = "macos") { "macos" } else { "linux" }
}

/// Runs `testguard run` over the fixture with the one-pass selection (tests and benches, never examples), `extra`
/// options and the environment `env`; returns its output and the report it wrote.
fn pass(dir: &Path, extra: &[&str], env: &[(&str, &str)]) -> (Output, Report) {
  let report = dir.join("report.json");

  let output = command(&manifest(), &own_target(dir), &report, extra, env)
    .args(["--tests", "--bench", "*"])
    .output()
    .expect("testguard runs");

  let body = std::fs::read_to_string(&report)
    .unwrap_or_else(|_| panic!("no report was written:\n{}", String::from_utf8_lossy(&output.stderr)));

  (output, serde_json::from_str(&body).expect("the report parses"))
}

/// A budgets file with an entry of its own, in this system's section, for each key of `keys`.
fn budgets_for(dir: &Path, keys: &[(&str, u64)]) -> std::path::PathBuf {
  let path = dir.join("budgets.toml");

  let mut text = String::new();

  for (key, rss_mib) in keys {
    // Writing to a `String` cannot fail.
    let _ = writeln!(
      text,
      "[{}.binary.\"{key}\"]\nrss_mib = {rss_mib}\nwall_secs = 60\n",
      own_section()
    );
  }

  std::fs::write(&path, text).expect("budgets");

  path
}

#[test]
fn an_example_runs_from_the_workspace_root_with_its_arguments() {
  let dir = scratch("example_runs");
  let root = tracked_tree(&dir);

  // The test binaries are given `--nocapture` after the inner `--`; the example must not see it.
  let report = dir.join("report.json");

  let output = command(
    &manifest(),
    &own_target(&dir),
    &report,
    &["--root", text(&root), "--example", "guard-fixture:hello --alpha 1 two"],
    &[
      ("FIXTURE_EXPECT_ARGS", "--alpha 1 two"),
      ("FIXTURE_EXPECT_DIR", text(&root)),
    ],
  )
  .args(["--tests", "--bench", "*", "--", "--nocapture"])
  .output()
  .expect("testguard runs");

  let stderr = String::from_utf8_lossy(&output.stderr);

  assert!(output.status.success(), "{stderr}");

  let parsed: Report = serde_json::from_str(&std::fs::read_to_string(&report).expect("a report")).expect("parses");

  assert_eq!(entry_of(&parsed, HELLO).outcome, Outcome::Passed, "{stderr}");
  assert_eq!(entry_of(&parsed, PROBE).outcome, Outcome::Passed);
  assert_eq!(entry_of(&parsed, "guard-fixture:bench/quick").outcome, Outcome::Passed);
  assert_eq!(parsed.work.examples, 1);
}

#[test]
fn a_failing_example_fails_the_run_and_shows_its_output() {
  let dir = scratch("example_fails");

  let (output, report) = pass(
    &dir,
    &["--example", "guard-fixture:hello"],
    &[("FIXTURE_EXAMPLE_FAIL", "1")],
  );

  assert!(!output.status.success());
  assert_eq!(entry_of(&report, HELLO).outcome, Outcome::Failed);
  assert_eq!(entry_of(&report, PROBE).outcome, Outcome::Passed, "the tests still ran");
  assert!(String::from_utf8_lossy(&output.stderr).contains("the example was told to fail"));
}

#[test]
fn an_example_is_judged_against_the_budget_of_its_key_without_the_repeat_suffix() {
  let dir = scratch("example_budget");
  let budgets = budgets_for(&dir, &[(HELLO, 1)]);

  let (output, report) = pass(
    &dir,
    &[
      "--budgets",
      text(&budgets),
      "--example",
      "guard-fixture:hello --alloc-mib 120",
      "--example",
      "guard-fixture:hello --alloc-mib 120",
    ],
    &[],
  );

  assert!(
    !output.status.success(),
    "an example over its memory budget fails the run"
  );

  for key in [HELLO, "guard-fixture:example/hello#2"] {
    let entry = entry_of(&report, key);

    assert_eq!(entry.budget_rss_mib, 1, "{key} is judged by the entry of `{HELLO}`");
    assert_eq!(entry.verdict, Verdict::OverMemory, "{key}");
  }

  assert!(String::from_utf8_lossy(&output.stdout).contains("OVER MEMORY BUDGET"));
}

#[test]
fn require_budgets_refuses_an_example_without_an_entry_of_its_own() {
  let dir = scratch("example_require");

  let budgets = budgets_for(
    &dir,
    &[
      (PROBE, 500),
      ("guard-fixture:hang", 500),
      ("guard-fixture:bin/guard-fixture", 500),
      ("guard-fixture:bench/quick", 500),
    ],
  );

  let output = command(
    &manifest(),
    &own_target(&dir),
    &dir.join("r.json"),
    &[
      "--budgets",
      text(&budgets),
      "--require-budgets",
      "--example",
      "guard-fixture:hello",
    ],
    &[],
  )
  .args(["--tests", "--bench", "*"])
  .output()
  .expect("testguard runs");

  let stderr = String::from_utf8_lossy(&output.stderr);

  assert_eq!(output.status.code(), Some(2));
  assert!(stderr.contains(HELLO), "{stderr}");
  assert!(
    !stderr.contains("guard-fixture:probe"),
    "the probe has an entry: {stderr}"
  );
  assert!(!stderr.contains("start:"), "nothing ran: {stderr}");
}

#[test]
fn update_budgets_writes_one_row_per_example_from_its_larger_run() {
  let dir = scratch("example_update");
  let budgets = dir.join("budgets.toml");

  let (output, report) = pass(
    &dir,
    &[
      "--budgets",
      text(&budgets),
      "--update-budgets",
      "--example",
      "guard-fixture:hello --alloc-mib 90",
      "--example",
      "guard-fixture:hello --alloc-mib 20",
    ],
    &[],
  );

  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

  let written = Budgets::load(&budgets).expect("the budgets file reads");
  let larger = entry_of(&report, HELLO)
    .max_rss_bytes
    .max(entry_of(&report, "guard-fixture:example/hello#2").max_rss_bytes)
    >> 20;

  assert!(written.is_explicit(HELLO));
  assert!(
    !written.is_explicit("guard-fixture:example/hello#2"),
    "a repeat has no row of its own"
  );
  assert!(
    written.get(HELLO).rss_mib >= larger * 3 / 2,
    "the row is 1.5 x the larger run ({larger} MiB): {}",
    written.get(HELLO).rss_mib
  );
  assert!(larger >= 90, "the larger run held its 90 MiB: {larger}");
}

#[test]
fn an_example_the_build_did_not_make_fails_before_anything_runs() {
  let dir = scratch("example_missing");

  let output = command(
    &manifest(),
    &own_target(&dir),
    &dir.join("r.json"),
    &["--example", "guard-fixture:no_such_example --flag"],
    &[],
  )
  .args(["--tests", "--bench", "*"])
  .output()
  .expect("testguard runs");

  let stderr = String::from_utf8_lossy(&output.stderr);

  assert_eq!(output.status.code(), Some(2));
  assert!(stderr.contains("guard-fixture:example/no_such_example"), "{stderr}");
  assert!(!stderr.contains("start:"), "nothing ran: {stderr}");
}

/// The first `git` on the path, so a shim can hand every call on to it.
fn real_git() -> std::path::PathBuf {
  let path = std::env::var_os("PATH").expect("a path");

  std::env::split_paths(&path)
    .map(|dir| dir.join("git"))
    .find(|candidate| candidate.is_file())
    .expect("git is installed")
}

/// Writes an executable `sh` shim `name` in `dir` that appends its arguments to `log` and runs `real` with them.
fn shim(dir: &Path, name: &str, real: &Path, log: &Path) {
  use std::os::unix::fs::PermissionsExt as _;

  let path = dir.join(name);

  std::fs::write(
    &path,
    format!(
      "#!/bin/sh\necho \"$@\" >> '{}'\nexec '{}' \"$@\"\n",
      log.display(),
      real.display()
    ),
  )
  .expect("the shim is written");

  std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).expect("the shim is executable");
}

/// The lines of a log, empty when nothing was ever appended.
fn lines_of(log: &Path) -> Vec<String> {
  std::fs::read_to_string(log)
    .unwrap_or_default()
    .lines()
    .map(str::to_owned)
    .collect()
}

#[test]
fn one_pass_runs_cargo_test_once_and_lists_the_tree_once() {
  let dir = scratch("one_pass");
  let root = tracked_tree(&dir);
  let cache = dir.join("cache");
  let bin = dir.join("shims");
  let cargo_log = dir.join("cargo.log");
  let git_log = dir.join("git.log");

  std::fs::create_dir_all(&bin).expect("the shim folder");

  shim(&bin, "cargo", Path::new(env!("CARGO")), &cargo_log);
  shim(&bin, "git", &real_git(), &git_log);

  let path = std::env::join_paths(
    std::iter::once(bin.clone()).chain(std::env::split_paths(&std::env::var_os("PATH").expect("a path"))),
  )
  .expect("a path");

  let report = dir.join("report.json");

  let output = command(
    &manifest(),
    &own_target(&dir),
    &report,
    &[
      "--cache",
      text(&cache),
      "--root",
      text(&root),
      "--example",
      "guard-fixture:hello",
      "--example",
      "guard-fixture:hello --alloc-mib 1",
    ],
    &[
      ("CARGO", text(&bin.join("cargo"))),
      ("PATH", path.to_str().expect("a UTF-8 path")),
    ],
  )
  .args(["--tests", "--bench", "*"])
  .output()
  .expect("testguard runs");

  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));

  let cargo_calls = lines_of(&cargo_log);
  let git_calls = lines_of(&git_log);

  let starting = |prefix: &str| cargo_calls.iter().filter(|call| call.starts_with(prefix)).count();

  assert_eq!(starting("test --no-run"), 1, "{cargo_calls:?}");
  assert_eq!(starting("build --examples"), 1, "{cargo_calls:?}");
  assert_eq!(cargo_calls.len(), 2, "no other cargo call: {cargo_calls:?}");
  assert_eq!(
    git_calls.iter().filter(|call| call.contains("ls-files")).count(),
    1,
    "{git_calls:?}"
  );

  let parsed: Report = serde_json::from_str(&std::fs::read_to_string(&report).expect("a report")).expect("parses");

  assert_eq!(
    parsed.work,
    Work {
      test_builds: 1,
      example_builds: 1,
      tracked_listings: 1,
      tree_digests: 1,
      examples: 2,
    }
  );
}

#[test]
fn a_run_without_a_cache_lists_and_digests_nothing() {
  let dir = scratch("no_cache_work");

  let (output, report) = pass(&dir, &[], &[]);

  assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
  assert_eq!(report.work.tracked_listings, 0);
  assert_eq!(report.work.tree_digests, 0);
  assert_eq!(report.work.test_builds, 1);
  assert_eq!(report.work.example_builds, 0, "no example was asked for");
  assert_eq!(report.work.examples, 0);
}
