//! The fixture package, the scratch folders and the runners the checks of the guard share.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use testguard::report::Report;

/// A budget key of the fixture's one test binary.
pub(crate) const PROBE: &str = "guard-fixture:probe";

/// The fixture package's manifest.
pub(crate) fn manifest() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixture/Cargo.toml")
}

/// A scratch folder no other process can share, removed when it drops; it derefs to its path.
pub(crate) struct Scratch(tempfile::TempDir);

impl std::ops::Deref for Scratch {
  type Target = Path;

  fn deref(&self) -> &Path {
    self.0.path()
  }
}

/// A fresh scratch folder for one test, under cargo's target scratch space, named after `name`.
pub(crate) fn scratch(name: &str) -> Scratch {
  let dir = tempfile::Builder::new()
    .prefix(&format!("{name}-"))
    .tempdir_in(env!("CARGO_TARGET_TMPDIR"))
    .expect("a scratch folder");

  Scratch(dir)
}

/// A git repository holding one tracked non-Rust file, to key the cache on.
pub(crate) fn tracked_tree(dir: &Path) -> PathBuf {
  let root = dir.join("tree");

  std::fs::create_dir_all(&root).expect("the tree folder");
  std::fs::write(root.join("fixture.toml"), "value = 1\n").expect("the tracked file");

  for arguments in [vec!["init", "--quiet"], vec!["add", "fixture.toml"]] {
    let status = Command::new("git")
      .arg("-C")
      .arg(&root)
      .args(arguments)
      .status()
      .expect("git runs");

    assert!(status.success());
  }

  root
}

/// The build folder the tests over the shared fixture use, so the fixture compiles once.
pub(crate) fn shared_target() -> PathBuf {
  Path::new(env!("CARGO_TARGET_TMPDIR")).join("fixture-target")
}

/// A `testguard run` command over the package at `manifest`, built in `target`, with `extra` options and the
/// environment `env`.
pub(crate) fn command(manifest: &Path, target: &Path, report: &Path, extra: &[&str], env: &[(&str, &str)]) -> Command {
  let mut command = Command::new(env!("CARGO_BIN_EXE_testguard"));

  command
    .arg("run")
    .args(["--report"])
    .arg(report)
    .args(extra)
    .args(["--", "--manifest-path"])
    .arg(manifest)
    .env("CARGO_TARGET_DIR", target)
    .env("THE_NO_DOTENV", "1")
    .envs(env.iter().copied());

  command
}

/// The build folder of a test of its own under `dir`.
///
/// A run with a result cache hashes the programs cargo links into the target folder, and every cargo run there links
/// them again; a test that looks at the cache therefore builds in a folder no other test builds in.
pub(crate) fn own_target(dir: &Path) -> PathBuf {
  dir.join("target")
}

/// Runs `testguard run` over the fixture with `extra` options and the environment `env`; a run with a cache builds in
/// a folder of its own, any other in the shared one.
pub(crate) fn guard(dir: &Path, extra: &[&str], env: &[(&str, &str)]) -> (Output, Report) {
  let target = if extra.contains(&"--cache") {
    own_target(dir)
  } else {
    shared_target()
  };

  guard_at(&manifest(), &target, dir, extra, env)
}

/// Runs `testguard run` over the package at `manifest`, and returns its output and the report it wrote.
pub(crate) fn guard_at(
  manifest: &Path,
  target: &Path,
  dir: &Path,
  extra: &[&str],
  env: &[(&str, &str)],
) -> (Output, Report) {
  let report = dir.join("report.json");

  let output = command(manifest, target, &report, extra, env)
    .output()
    .expect("testguard runs");

  let text = std::fs::read_to_string(&report).unwrap_or_else(|_| {
    panic!("no report was written:\n{}", String::from_utf8_lossy(&output.stderr));
  });

  (output, serde_json::from_str(&text).expect("the report parses"))
}

/// The entry of the binary called `key` in a report.
pub(crate) fn entry_of<'a>(report: &'a Report, key: &str) -> &'a testguard::report::Entry {
  report
    .entries
    .iter()
    .find(|entry| entry.key == key)
    .expect("the binary is in the report")
}

/// The probe's entry in a report.
pub(crate) fn probe(report: &Report) -> &testguard::report::Entry {
  entry_of(report, PROBE)
}

/// A path as text, for an argument.
pub(crate) fn text(path: &Path) -> &str {
  path.to_str().expect("a UTF-8 path")
}
