//! The errors of the `weights` module.

use std::path::PathBuf;

use super::{Format, Naming};

/// The errors of the `weights` module.
#[derive(Debug, thiserror::Error)]
pub enum WeightsError {
  /// An operation a container cannot hold, stated before anything is written.
  #[error("{format}: {reason}")]
  Unsupported {
    /// The container.
    format: Format,
    /// What it cannot do, in words.
    reason: &'static str,
  },

  /// A naming the container does not hold.
  #[error("a {format} file holds {holds} names, not {asked} names")]
  Naming {
    /// The container.
    format: Format,
    /// The naming it holds.
    holds: Naming,
    /// The naming asked for.
    asked: Naming,
  },

  /// A tensor of an element type no weight file of this workspace holds.
  #[error("tensor `{path}` is {dtype}, which no weight file of this workspace holds")]
  Dtype {
    /// The tensor's path.
    path: String,
    /// Its element type.
    dtype: String,
  },

  /// A tensor's bytes could not be read, from the module or from a file.
  #[error("cannot read tensor `{path}`: {reason}")]
  Tensor {
    /// The tensor's path.
    path: String,
    /// What went wrong.
    reason: String,
  },

  /// One of Burn's stores failed.
  #[error("{format}: {reason}")]
  Store {
    /// The container.
    format: Format,
    /// What the store said.
    reason: String,
  },

  /// The file lacks tensors the module has, and the load was not partial.
  #[error("{} of the module's tensors are not in {}: {}", missing.len(), path.display(), missing.join(", "))]
  Missing {
    /// The file.
    path: PathBuf,
    /// The module's paths the file lacks.
    missing: Vec<String>,
  },

  /// Tensors that are in the file but do not fit the module (a shape or an element type differs).
  #[error("{} tensors of {} do not fit the module: {}", errors.len(), path.display(), errors.join("; "))]
  Apply {
    /// The file.
    path: PathBuf,
    /// One line per tensor that did not apply.
    errors: Vec<String>,
  },

  /// A key-remapping pattern that is not a regular expression.
  #[error("remap pattern `{pattern}`: {reason}")]
  Remap {
    /// The pattern.
    pattern: String,
    /// What the regular-expression parser said.
    reason: String,
  },

  /// A metadata key this module writes itself.
  #[error("metadata key `{key}` is written by the weights module itself")]
  Reserved {
    /// The key.
    key: String,
  },

  /// An optimiser state that does not match the module, or that a file holds malformed.
  #[error("optimiser state: {reason}")]
  State {
    /// What is wrong, in words.
    reason: String,
  },

  /// An export card could not be serialised.
  #[error("export card: {reason}")]
  Sidecar {
    /// What the serialiser said.
    reason: String,
  },

  /// A file could not be read.
  #[error("cannot read {}: {source}", path.display())]
  Read {
    /// The file.
    path: PathBuf,
    /// What the operating system said.
    source: std::io::Error,
  },

  /// A staged save could not put its files in place; whatever stood at their names before is back.
  #[error("cannot write {}: {reason}", path.display())]
  Stage {
    /// The weight file.
    path: PathBuf,
    /// What went wrong.
    reason: String,
  },

  /// A path that does not name a file.
  #[error("{} does not name a file", path.display())]
  Path {
    /// The path.
    path: PathBuf,
  },
}
