//! Store errors.

use std::path::PathBuf;

use crate::key::Key;

/// A boxed error returned by a producer closure.
pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Everything that can go wrong in the store.
#[derive(Debug, thiserror::Error)]
pub enum StoreError {
  /// A filesystem operation failed.
  #[error("I/O error at {path}: {source}")]
  Io {
    /// The path the operation touched.
    path: PathBuf,
    /// The underlying error.
    source: std::io::Error,
  },
  /// A manifest or stamp could not be read or written as JSON.
  #[error("JSON error at {path}: {source}")]
  Json {
    /// The file involved.
    path: PathBuf,
    /// The underlying error.
    source: serde_json::Error,
  },
  /// Recipe parameters could not be serialised.
  #[error("recipe parameters are not serialisable: {source}")]
  Params {
    /// The underlying error.
    source: serde_json::Error,
  },
  /// Text that should have been a 64-character hex key was not.
  #[error("not a valid key: {0:?}")]
  InvalidKey(String),
  /// A stored file no longer matches its manifest. The artifact has been quarantined.
  #[error("artifact {key} is corrupt: {path} does not match its manifest")]
  Corrupt {
    /// The artifact.
    key: Key,
    /// The file that failed verification, relative to the artifact.
    path: String,
  },
  /// The producer closure failed; nothing was published.
  #[error("producer for {key} failed: {source}")]
  Producer {
    /// The artifact being produced.
    key: Key,
    /// The producer's error.
    source: BoxError,
  },
  /// A producer declared deterministic gave two different outputs for one key.
  #[error("producer for {key} is not deterministic: local output {local}, remote output {remote}")]
  Nondeterministic {
    /// The artifact.
    key: Key,
    /// Output hash held locally.
    local: Key,
    /// Output hash held by the remote tier.
    remote: Key,
  },
  /// A file path was absolute, empty, or tried to leave its artifact (`..`).
  #[error("invalid artifact path {0:?}: use a relative path without '..'")]
  InvalidPath(String),
  /// No pin of this name exists.
  #[error("no pin named {0:?}")]
  PinNotFound(String),
  /// A pin name contained characters other than letters, digits, `-`, `_` and `.`.
  #[error("invalid pin name {0:?}: use letters, digits, '-', '_' and '.'")]
  InvalidPinName(String),
  /// No store root was given, no zte-rs checkout was found, and no data directory is known.
  #[error("no store root given: name one or set ZTE_STORE (no zte-rs checkout and no home or data directory found)")]
  NoDefaultRoot,
  /// `ZTE_STORE` held a relative path, which would name a different store in every directory.
  #[error("ZTE_STORE must be an absolute path, not {0:?}")]
  RelativeStoreEnv(PathBuf),
}

/// Attaches a path to an I/O error.
pub(crate) fn io(path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> StoreError {
  let path = path.into();
  move |source| StoreError::Io { path, source }
}

/// Attaches a path to a JSON error.
pub(crate) fn json(path: impl Into<PathBuf>) -> impl FnOnce(serde_json::Error) -> StoreError {
  let path = path.into();
  move |source| StoreError::Json { path, source }
}
