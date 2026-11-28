//! Examples: built once with `cargo build --examples`, then run as jobs beside the test binaries.

use std::path::PathBuf;
use std::process::{Command, Stdio};

use crate::discover::{CargoKind, Reason, cargo, manifest_dir, messages, package_name, rendered_errors};
use crate::error::{GuardError, spawn_of};

/// Cargo flags that choose targets, and so mean nothing to the example build; each takes no value.
const TARGET_FLAGS: [&str; 6] = ["--lib", "--bins", "--tests", "--benches", "--examples", "--all-targets"];

/// Cargo flags that name one target and take its name as the next argument or after `=`.
const TARGET_NAME_FLAGS: [&str; 4] = ["--bin", "--test", "--bench", "--example"];

/// Flags of `cargo test` that `cargo build` does not accept.
const TEST_ONLY_FLAGS: [&str; 3] = ["--doc", "--no-run", "--no-fail-fast"];

/// One example to run: the package that owns it, its name, and the arguments it is given.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Example {
  /// The package that owns the example.
  pub package: String,
  /// The example's name.
  pub name: String,
  /// The arguments it runs with.
  pub arguments: Vec<String>,
}

impl Example {
  /// Reads `PACKAGE:NAME [ARG ...]`; the spec is split on ASCII whitespace, so no argument may hold a space.
  ///
  /// # Errors
  ///
  /// [`GuardError::Example`] if the first word is not `PACKAGE:NAME` with both parts non-empty.
  pub fn parse(spec: &str) -> Result<Self, GuardError> {
    let invalid = |reason: &str| GuardError::Example {
      spec: spec.to_owned(),
      reason: reason.to_owned(),
    };

    let mut words = spec.split_ascii_whitespace();

    let Some((package, name)) = words.next().and_then(|first| first.split_once(':')) else {
      return Err(invalid(
        "expected PACKAGE:NAME followed by its arguments (split on whitespace, so no argument may hold a space)",
      ));
    };

    if package.is_empty() || name.is_empty() {
      return Err(invalid("the package and the example name must both be given"));
    }

    Ok(Self {
      package: package.to_owned(),
      name: name.to_owned(),
      arguments: words.map(str::to_owned).collect(),
    })
  }

  /// The budget key of every run of this example: `package:example/name`.
  #[must_use]
  pub fn key(&self) -> String {
    format!("{}:example/{}", self.package, self.name)
  }
}

/// One example executable cargo built.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExampleBinary {
  /// The package that owns it.
  pub package: String,
  /// The example's name.
  pub name: String,
  /// The executable.
  pub executable: PathBuf,
  /// The package's folder.
  pub manifest_dir: PathBuf,
}

/// The cargo arguments of the example build: those of the test build without the ones that choose targets (or only
/// `cargo test` knows), so packages, features and profile stay what the tests were built with.
#[must_use]
pub fn selection_arguments(cargo_arguments: &[String]) -> Vec<String> {
  let mut kept = Vec::new();
  let mut arguments = cargo_arguments.iter();

  while let Some(argument) = arguments.next() {
    let (flag, attached) = match argument.split_once('=') {
      Some((flag, _)) => (flag, true),
      None => (argument.as_str(), false),
    };

    if TARGET_FLAGS.contains(&flag) || TEST_ONLY_FLAGS.contains(&flag) {
      continue;
    }

    if TARGET_NAME_FLAGS.contains(&flag) {
      // `--bench x` carries its name in the next argument; `--bench=x` already did.
      if !attached {
        arguments.next();
      }

      continue;
    }

    kept.push(argument.clone());
  }

  kept
}

/// Builds every example with `cargo build --examples` and returns the executables, sorted by package and name.
///
/// Cargo's own progress goes to this process's error stream.
///
/// # Errors
///
/// [`GuardError::Spawn`] if cargo cannot start, [`GuardError::Cargo`] if it fails to build.
pub fn build_examples(cargo_arguments: &[String]) -> Result<Vec<ExampleBinary>, GuardError> {
  let output = Command::new(cargo())
    .args(["build", "--examples", "--message-format=json"])
    .args(selection_arguments(cargo_arguments))
    .stdin(Stdio::null())
    .stderr(Stdio::inherit())
    .output()
    .map_err(spawn_of("cargo build --examples"))?;

  if !output.status.success() {
    return Err(GuardError::Cargo(format!(
      "{}`cargo build --examples` failed with {}",
      rendered_errors(&String::from_utf8_lossy(&output.stdout)),
      output.status
    )));
  }

  Ok(parse_examples(&String::from_utf8_lossy(&output.stdout)))
}

/// Reads the example executables out of cargo's JSON message lines, sorted and without repeats.
#[must_use]
pub fn parse_examples(stdout: &str) -> Vec<ExampleBinary> {
  let mut found: Vec<ExampleBinary> = messages(stdout)
    .filter(|message| message.reason == Reason::CompilerArtifact)
    .filter_map(|message| {
      let target = message.target?;
      let executable = message.executable?;

      // A library-type example has no executable and a test-profile one is a harness, not the program.
      if !target.kind.contains(&CargoKind::Example) || message.profile.is_some_and(|profile| profile.test) {
        return None;
      }

      Some(ExampleBinary {
        package: package_name(&message.package_id),
        name: target.name,
        executable: PathBuf::from(executable),
        manifest_dir: manifest_dir(&message.manifest_path),
      })
    })
    .collect();

  found.sort_by(|a, b| (&a.package, &a.name).cmp(&(&b.package, &b.name)));
  found.dedup_by(|a, b| a.package == b.package && a.name == b.name);

  found
}

#[cfg(test)]
mod tests;
