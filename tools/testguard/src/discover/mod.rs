//! Finding the test executables: `cargo test --no-run` with JSON messages, read for every test artifact.

use std::collections::HashSet;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use serde::Deserialize;

use crate::error::{GuardError, spawn_of};

/// One test executable cargo built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TestBinary {
  /// The package it belongs to.
  pub package: String,
  /// The target within the package: `lib`, `bin/<name>`, `bench/<name>`, or the integration test's name.
  pub target: String,
  /// The executable.
  pub executable: PathBuf,
  /// The package's folder, the working directory cargo gives its tests.
  pub manifest_dir: PathBuf,
}

impl TestBinary {
  /// The key budgets are filed under: `package:target`.
  #[must_use]
  pub fn key(&self) -> String {
    format!("{}:{}", self.package, self.target)
  }
}

/// Everything one `cargo test --no-run` built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Discovery {
  /// The test executables, in a stable order.
  pub binaries: Vec<TestBinary>,
  /// Every executable that is not a test harness (binaries, examples), sorted: a test may start one of them.
  pub programs: Vec<PathBuf>,
}

/// What a cargo message is about, as its `reason` says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Reason {
  /// An artifact was built: the one reason that names executables.
  CompilerArtifact,
  /// Any other message (diagnostics, build scripts, the end of the build).
  #[serde(other)]
  Other,
}

/// The kind of a cargo target, as a message's `target.kind` lists it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum CargoKind {
  /// A library, in cargo's default form.
  Lib,
  /// A Rust library.
  Rlib,
  /// A procedural macro.
  ProcMacro,
  /// A C dynamic library.
  Cdylib,
  /// A Rust dynamic library.
  Dylib,
  /// A binary.
  Bin,
  /// A benchmark.
  Bench,
  /// An example.
  Example,
  /// Any other kind (an integration test, a build script, a static library).
  #[serde(other)]
  Other,
}

impl CargoKind {
  /// Whether a target of this kind is a library, whose tests are filed under `lib`.
  const fn is_library(self) -> bool {
    matches!(
      self,
      Self::Lib | Self::Rlib | Self::ProcMacro | Self::Cdylib | Self::Dylib
    )
  }
}

/// A cargo message line, with only the fields this reads.
#[derive(Deserialize)]
pub(crate) struct Message {
  /// What the message is about; test executables come in `compiler-artifact` messages.
  pub(crate) reason: Reason,
  /// The package, in cargo's id format.
  #[serde(default)]
  pub(crate) package_id: String,
  /// The target the artifact was built from.
  pub(crate) target: Option<Target>,
  /// The package's manifest.
  #[serde(default)]
  pub(crate) manifest_path: String,
  /// The executable, for an artifact that is one.
  pub(crate) executable: Option<String>,
  /// The profile the artifact was built with.
  pub(crate) profile: Option<Profile>,
  /// The diagnostic, for a `compiler-message`.
  #[serde(rename = "message")]
  pub(crate) diagnostic: Option<Diagnostic>,
}

/// The `message` of a `compiler-message`: a diagnostic, as rustc renders it.
#[derive(Deserialize)]
pub(crate) struct Diagnostic {
  /// How bad it is.
  pub(crate) level: Level,
  /// The diagnostic as rustc would print it without JSON.
  pub(crate) rendered: Option<String>,
}

/// The `target` of a cargo message.
#[derive(Deserialize)]
pub(crate) struct Target {
  /// The target's name.
  pub(crate) name: String,
  /// Its kinds (`lib`, `bin`, `test`, `bench`, `example`, ...).
  pub(crate) kind: Vec<CargoKind>,
}

/// The `profile` of a cargo message.
#[derive(Deserialize)]
pub(crate) struct Profile {
  /// Whether the artifact is a test harness build.
  pub(crate) test: bool,
}

/// The level of a diagnostic: what a failed build must show, or anything else.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
pub(crate) enum Level {
  /// An error.
  #[serde(rename = "error")]
  Error,
  /// A compiler crash.
  #[serde(rename = "error: internal compiler error")]
  Ice,
  /// A warning, a note, help.
  #[serde(other)]
  Other,
}

/// The cargo message lines in `stdout`; lines that are not messages are skipped.
pub(crate) fn messages(stdout: &str) -> impl Iterator<Item = Message> {
  stdout
    .lines()
    .filter_map(|line| serde_json::from_str::<Message>(line).ok())
}

/// The rendered errors among cargo's JSON message lines, joined: with `--message-format=json` rustc writes them to
/// standard output, so a failed build would otherwise say only how many there were.
pub(crate) fn rendered_errors(stdout: &str) -> String {
  messages(stdout)
    .filter_map(|message| message.diagnostic)
    .filter(|diagnostic| diagnostic.level != Level::Other)
    .filter_map(|diagnostic| diagnostic.rendered)
    .collect()
}

/// Splits the arguments after `--` into those for `cargo test` and those for each test binary: at the first `--`.
#[must_use]
pub fn split_arguments(arguments: &[String]) -> (&[String], &[String]) {
  match arguments.iter().position(|argument| argument == "--") {
    Some(position) => (&arguments[..position], &arguments[position + 1..]),
    None => (arguments, &[]),
  }
}

/// The cargo to run: `CARGO` when the environment names one, else `cargo` from the path.
pub(crate) fn cargo() -> std::ffi::OsString {
  std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into())
}

/// Builds the tests with `cargo test --no-run` and returns every test executable, in a stable order, with the other
/// executables the build made.
///
/// Cargo's own progress goes to this process's error stream.
///
/// # Errors
///
/// [`GuardError::Spawn`] if cargo cannot start, [`GuardError::Cargo`] if it fails to build.
pub fn discover(cargo_arguments: &[String]) -> Result<Discovery, GuardError> {
  let output = Command::new(cargo())
    .args(["test", "--no-run", "--message-format=json"])
    .args(cargo_arguments)
    .stdin(Stdio::null())
    .stderr(Stdio::inherit())
    .output()
    .map_err(spawn_of("cargo test --no-run"))?;

  if !output.status.success() {
    return Err(GuardError::Cargo(format!(
      "{}`cargo test --no-run` failed with {}",
      rendered_errors(&String::from_utf8_lossy(&output.stdout)),
      output.status
    )));
  }

  let stdout = String::from_utf8_lossy(&output.stdout);

  Ok(Discovery {
    binaries: parse_artifacts(&stdout),
    programs: parse_programs(&stdout),
  })
}

/// Reads the executables that are not test harnesses out of cargo's JSON message lines, sorted and without repeats.
#[must_use]
pub fn parse_programs(stdout: &str) -> Vec<PathBuf> {
  let mut programs: Vec<PathBuf> = stdout
    .lines()
    .filter_map(|line| serde_json::from_str::<Message>(line).ok())
    .filter(|message| {
      message.reason == Reason::CompilerArtifact && !message.profile.as_ref().is_some_and(|profile| profile.test)
    })
    .filter_map(|message| message.executable)
    .map(PathBuf::from)
    .collect();

  programs.sort();
  programs.dedup();

  programs
}

/// Reads the test executables out of cargo's JSON message lines; lines that are not messages are skipped.
#[must_use]
pub fn parse_artifacts(stdout: &str) -> Vec<TestBinary> {
  let mut seen = HashSet::new();
  let mut binaries = Vec::new();

  for message in stdout
    .lines()
    .filter_map(|line| serde_json::from_str::<Message>(line).ok())
  {
    if message.reason != Reason::CompilerArtifact || !message.profile.is_some_and(|profile| profile.test) {
      continue;
    }

    let (Some(executable), Some(target)) = (message.executable, message.target) else {
      continue;
    };

    // A test binary reached through two targets (a library and its unit-test build) is run once.
    if !seen.insert(executable.clone()) {
      continue;
    }

    let manifest_dir = manifest_dir(&message.manifest_path);

    binaries.push(TestBinary {
      package: package_name(&message.package_id),
      target: target_name(&target),
      executable: PathBuf::from(executable),
      manifest_dir,
    });
  }

  binaries.sort_by_key(TestBinary::key);

  binaries
}

/// The folder of a package's manifest, which is the working directory cargo gives its tests and examples.
pub(crate) fn manifest_dir(manifest_path: &str) -> PathBuf {
  PathBuf::from(manifest_path).parent().map_or_default(PathBuf::from)
}

/// The package name in a cargo package id, in either of cargo's formats.
///
/// `path+file:///x/the-store#0.1.0` names the package by its folder; `registry+...#serde@1.0.0` and the older
/// `the-store 0.1.0 (path+file:///x)` name it outright.
pub(crate) fn package_name(id: &str) -> String {
  if let Some((location, fragment)) = id.split_once('#') {
    return match fragment.split_once('@') {
      Some((name, _)) => name.to_owned(),
      None if fragment.starts_with(|c: char| c.is_ascii_digit()) => {
        location.rsplit('/').next().unwrap_or(location).to_owned()
      }
      None => fragment.to_owned(),
    };
  }

  id.split_whitespace().next().unwrap_or(id).to_owned()
}

/// The target part of a budget key: `lib` for a library, `bin/<name>` for a binary, `bench/<name>` for a benchmark, the
/// name otherwise.
fn target_name(target: &Target) -> String {
  let has = |kind: CargoKind| target.kind.contains(&kind);

  if has(CargoKind::Bin) {
    format!("bin/{}", target.name)
  } else if has(CargoKind::Bench) {
    // A benchmark may share its name with an integration test.
    format!("bench/{}", target.name)
  } else if target.kind.iter().any(|kind| kind.is_library()) {
    "lib".to_owned()
  } else {
    target.name.clone()
  }
}

#[cfg(test)]
mod tests;
