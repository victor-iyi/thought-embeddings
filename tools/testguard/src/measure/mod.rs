//! Measuring one test binary: its wall time and peak resident memory, read by a child that is its only parent.
//!
//! `getrusage(RUSAGE_CHILDREN)` is a high-water mark over every child the calling process has waited for, so one
//! measuring process per binary gives that binary's own peak (and that of whatever it started) with no `unsafe`.

use std::ffi::OsString;
use std::os::fd::AsFd as _;
use std::os::unix::process::ExitStatusExt as _;
use std::process::{Command, Stdio};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::{GuardError, spawn_of};

/// What one measured run did.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Measured {
  /// The exit code; `None` when a signal ended the process.
  pub exit_code: Option<i32>,
  /// The signal that ended the process, if one did.
  pub signal: Option<i32>,
  /// Wall time, in seconds.
  pub wall_secs: f64,
  /// Peak resident memory, in bytes; 0 where the system cannot say.
  pub max_rss_bytes: u64,
}

impl Measured {
  /// Whether the process exited with code 0.
  #[must_use]
  pub fn success(&self) -> bool {
    self.exit_code == Some(0)
  }
}

/// Runs `command` (program first), with the test output on this process's error stream, and measures it.
///
/// Standard output stays free for the one JSON line [`print()`] writes, so a parent reads it without sifting through
/// the test's own output.
///
/// # Errors
///
/// [`GuardError::Spawn`] if the program cannot start, [`GuardError::Measure`] if there is no program.
pub fn run(command: &[OsString]) -> Result<Measured, GuardError> {
  let (program, arguments) = command
    .split_first()
    .ok_or_else(|| GuardError::Measure("nothing to measure: no program was given".to_owned()))?;

  let started = Instant::now();

  let mut child = Command::new(program);

  child.args(arguments).stdin(Stdio::null());

  // The child's output joins this process's error stream; the standard output is the result line's alone.
  if let Ok(stderr) = std::io::stderr().as_fd().try_clone_to_owned() {
    child.stdout(Stdio::from(stderr));
  } else {
    child.stdout(Stdio::null());
  }

  let status = child.status().map_err(spawn_of(program.to_string_lossy()))?;

  let wall_secs = started.elapsed().as_secs_f64();

  Ok(Measured {
    exit_code: status.code(),
    signal: status.signal(),
    wall_secs,
    max_rss_bytes: children_max_rss(),
  })
}

/// Runs `command` as [`run`] does and prints the result as one JSON line on standard output.
///
/// # Errors
///
/// As [`run`], and [`GuardError::Measure`] if the result cannot be written.
pub fn print(command: &[OsString]) -> Result<(), GuardError> {
  let measured = run(command)?;

  let line = serde_json::to_string(&measured).map_err(|error| GuardError::Measure(error.to_string()))?;

  println!("{line}");

  Ok(())
}

/// The measured result in a measuring child's standard output: its last line that parses as one.
///
/// # Errors
///
/// [`GuardError::Measure`] if no line does.
pub fn parse_result(stdout: &str) -> Result<Measured, GuardError> {
  stdout
    .lines()
    .rev()
    .find_map(|line| serde_json::from_str::<Measured>(line).ok())
    .ok_or_else(|| GuardError::Measure("the measuring child printed no result".to_owned()))
}

/// The largest peak resident memory of the children this process has waited for, in bytes.
fn children_max_rss() -> u64 {
  use nix::sys::resource::{UsageWho, getrusage};

  let Ok(usage) = getrusage(UsageWho::RUSAGE_CHILDREN) else {
    return 0;
  };

  rss_bytes(usage.max_rss(), cfg!(target_vendor = "apple"))
}

// `ru_maxrss` is in bytes on Apple systems and in kilobytes everywhere else.
/// A `getrusage` maximum resident set size in bytes, whatever unit the system reports it in.
fn rss_bytes(max_rss: impl TryInto<u64>, apple: bool) -> u64 {
  let reported = max_rss.try_into().unwrap_or(0);

  if apple { reported } else { reported.saturating_mul(1024) }
}

#[cfg(test)]
mod tests;
