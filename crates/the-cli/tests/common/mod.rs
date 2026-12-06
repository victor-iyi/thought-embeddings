//! Runs the `the` binary as a user would, isolated from the developer's environment.

// Each test binary compiles this module on its own and uses only some of it.
#![allow(dead_code, reason = "each test binary uses a subset of these helpers")]

use std::ffi::OsStr;
use std::path::Path;
use std::process::{Command, Output};

use serde_json::Value;
use the::dotenv::NO_DOTENV_ENV;
use the::testing::{DemoWorkspace, demo_workspace};

// One definition of the fixture for the binary's unit tests and for these tests.
#[path = "../../src/ingest/fixture.rs"]
#[expect(
  clippy::expect_used,
  reason = "outside the binary's `cfg(test)` the fixture's documented panic is linted"
)]
mod fixture;

/// What each test returns: its first error fails it.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Every environment variable `the` reads a default from; removed so a developer's shell cannot change a test.
pub const ISOLATED_ENV: [&str; 10] = [
  "THE_STORE",
  "THE_STORE_REMOTE",
  "THE_DATA",
  "THE_PARITY",
  "THE_LOG",
  "NO_COLOR",
  "THE_DEVICE",
  "THE_HF_TOKEN",
  "THE_HF_ENDPOINT",
  "THE_DASH_BIND",
];

// A full run of one benchmark that hashes a few hundred bytes: it measures, saves and pins in well under a second.
/// `the bench` arguments for the smallest run that still saves a report.
pub const SMALL_BENCH: [&str; 4] = ["bench", "--suite", "store", "recipe/key/small"];

/// Runs `the --store <store> --color never -q <args>` with `env` set on top of a cleaned environment.
///
/// # Errors
///
/// An I/O error if the binary cannot be started.
pub fn the_with(store: &Path, args: &[&str], env: &[(&str, &OsStr)]) -> std::io::Result<Output> {
  let mut command = binary();

  command
    .arg("--store")
    .arg(store)
    .args(["--color", "never", "-q"])
    .args(args);

  for (var, value) in env {
    command.env(var, value);
  }

  command.output()
}

/// Runs `the --store <store> --color never -q <args>` in a cleaned environment.
///
/// # Errors
///
/// An I/O error if the binary cannot be started.
pub fn the(store: &Path, args: &[&str]) -> std::io::Result<Output> {
  the_with(store, args, &[])
}

/// The `the` binary in a cleaned environment: the workspace's `.env` turned off and every [`ISOLATED_ENV`] variable
/// removed.
///
/// The binary is built inside this workspace, so without the switch it would read the developer's `.env`. And a
/// variable the developer exported (a remote tier, say) would otherwise reach every test that starts the binary.
pub fn binary() -> Command {
  isolated(Command::new(env!("CARGO_BIN_EXE_the")))
}

/// The `the` binary started by `launcher` (`nohup`, say), in the same cleaned environment as [`binary`].
pub fn binary_under(launcher: &str) -> Command {
  let mut command = Command::new(launcher);
  command.arg(env!("CARGO_BIN_EXE_the"));

  isolated(command)
}

/// `command` with the workspace's `.env` turned off and every [`ISOLATED_ENV`] variable removed.
fn isolated(mut command: Command) -> Command {
  command.env(NO_DOTENV_ENV, "1");

  for var in ISOLATED_ENV {
    command.env_remove(var);
  }

  command
}

/// A stream's bytes as text, invalid UTF-8 replaced.
pub fn text(bytes: &[u8]) -> String {
  String::from_utf8_lossy(bytes).into_owned()
}

/// A MAT v5 file holding `sentenceData`, a `1 x 1` struct whose one field `content` is the char `text`.
pub fn results_file(text: &str) -> Vec<u8> {
  fixture::results_file(text)
}

/// A demo workspace in a fresh folder, which goes with the returned directory.
///
/// # Errors
///
/// The workspace cannot be written.
pub fn demo() -> Result<(tempfile::TempDir, DemoWorkspace), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let made = demo_workspace(&dir.path().join("demo"))?;

  Ok((dir, made))
}

/// `the --color never -q <args>` in a cleaned environment, run from inside the demo workspace `made`.
pub fn in_demo(made: &DemoWorkspace, args: &[&str]) -> Command {
  let mut command = binary();
  command
    .current_dir(&made.root)
    .args(["--color", "never", "-q"])
    .args(args);

  command
}

/// Runs [`in_demo`] to its end.
///
/// # Errors
///
/// An I/O error if the binary cannot be started.
pub fn run_in(made: &DemoWorkspace, args: &[&str]) -> std::io::Result<Output> {
  in_demo(made, args).output()
}

/// Runs [`in_demo`] with `--json` and reads its one document, failing with its stderr when it did not succeed.
///
/// # Errors
///
/// The binary fails, or prints something that is not one JSON document.
pub fn json_in(made: &DemoWorkspace, args: &[&str]) -> Result<Value, Box<dyn std::error::Error>> {
  let output = run_in(made, &[&["--json"], args].concat())?;
  assert!(output.status.success(), "{args:?}: {}", text(&output.stderr));

  Ok(serde_json::from_slice(&output.stdout)?)
}

/// Runs [`in_demo`] and returns its stderr, failing when it exited with any status but `code`.
///
/// # Errors
///
/// An I/O error if the binary cannot be started.
pub fn refused_in(made: &DemoWorkspace, args: &[&str], code: i32) -> Result<String, Box<dyn std::error::Error>> {
  let output = run_in(made, args)?;
  let stderr = text(&output.stderr);

  assert_eq!(output.status.code(), Some(code), "{args:?}: {stderr}");
  assert!(
    output.stdout.is_empty() || code != 2,
    "{args:?} printed on stdout before it was refused"
  );

  Ok(stderr)
}

/// Trains the demo's `base` arm with the held-out subject `held_out` and seed 1 (the fold's states kept as `last`, so
/// an export can carry the optimiser state) and returns the run's key as `the train run --json` prints it.
///
/// # Errors
///
/// The run fails.
pub fn trained(made: &DemoWorkspace, held_out: &str) -> Result<String, Box<dyn std::error::Error>> {
  let document = json_in(
    made,
    &[
      "train",
      "run",
      "demo",
      "--dataset",
      "demo",
      "--held-out",
      held_out,
      "--seed",
      "1",
      "--set",
      "exec.checkpoint.keep=last",
    ],
  )?;

  Ok(document["run"].as_str().ok_or("the run's key")?.to_owned())
}
