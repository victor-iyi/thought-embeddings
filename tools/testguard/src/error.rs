//! The errors the guard returns: files it cannot read, programs it cannot start, output it cannot understand.

use std::fmt::Display;
use std::io;

/// Everything that can stop the guard before a verdict.
///
/// # Examples
///
/// ```
/// use testguard::GuardError;
///
/// let error = GuardError::Spawn { command: "cargo".into(), source: std::io::Error::other("not found") };
/// assert_eq!(error.to_string(), "cannot start `cargo`");
///
/// let error = GuardError::Example { spec: "demo".into(), reason: "no package".into() };
/// assert_eq!(error.to_string(), "the example `demo` is not `PACKAGE:NAME [ARG ...]`: no package");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum GuardError {
  /// A file or folder could not be read or written.
  #[error("cannot read or write {path}")]
  Io {
    /// What was being accessed.
    path: String,
    /// The operating system's reason.
    source: io::Error,
  },
  /// A program could not be started.
  #[error("cannot start `{command}`")]
  Spawn {
    /// The program, as typed.
    command: String,
    /// The operating system's reason.
    source: io::Error,
  },
  /// `cargo` ran but did not give a usable answer.
  #[error("{0}")]
  Cargo(String),
  /// The budgets file does not parse.
  #[error("the budgets file {path} is not valid: {message}")]
  Budgets {
    /// The file.
    path: String,
    /// What the parser said.
    message: String,
  },
  /// Binaries have no budget entry of their own, and the run was told to require one.
  #[error(
    "{} test binaries, bench targets or examples have no entry in the budgets file: {}; run `testguard run --update-budgets -- <the same \
     arguments>` to measure them",
    .binaries.len(),
    .binaries.join(", ")
  )]
  MissingBudgets {
    /// The `package:target` keys without an entry.
    binaries: Vec<String>,
  },
  /// An `--example` spec is not `PACKAGE:NAME [ARG ...]`.
  #[error("the example `{spec}` is not `PACKAGE:NAME [ARG ...]`: {reason}")]
  Example {
    /// The spec, as typed.
    spec: String,
    /// What is wrong with it.
    reason: String,
  },
  /// A measuring child gave no result line.
  #[error("{0}")]
  Measure(String),
}

/// A closure that wraps an I/O error with the thing that was being accessed.
pub(crate) fn io_at(path: impl Display) -> impl FnOnce(io::Error) -> GuardError {
  let path = path.to_string();

  move |source| GuardError::Io { path, source }
}

/// A closure that wraps a start-up error with the program that failed to start.
pub(crate) fn spawn_of(command: impl Display) -> impl FnOnce(io::Error) -> GuardError {
  let command = command.to_string();

  move |source| GuardError::Spawn { command, source }
}
