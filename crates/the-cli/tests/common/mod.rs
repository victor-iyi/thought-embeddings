//! Runs the `the` binary as a user would, isolated from the developer's environment.

// Each test binary compiles this module on its own and uses only some of it.
#![allow(dead_code, reason = "each test binary uses a subset of these helpers")]

use std::ffi::OsStr;
use std::path::Path;
use std::process::{Command, Output};

use the::dotenv::NO_DOTENV_ENV;

// One definition of the fixture for the binary's unit tests and for these tests.
#[path = "../../src/ingest/fixture.rs"]
mod fixture;

/// What each test returns: its first error fails it.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Every environment variable `the` reads a default from; removed so a developer's shell cannot change a test.
pub const ISOLATED_ENV: [&str; 6] = [
  "THE_STORE",
  "THE_STORE_REMOTE",
  "THE_DATA",
  "THE_PARITY",
  "THE_LOG",
  "NO_COLOR",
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
