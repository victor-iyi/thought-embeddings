//! Store errors: one enum, [`StoreError`], for everything the store can report.
//!
//! Every variant that concerns a file carries its path, so a message says where the problem is, not only what it was.
//!
//! ```
//! use the_store::{Store, StoreError};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//! match store.unpin("never-made") {
//!   Err(StoreError::PinNotFound(name)) => assert_eq!(name, "never-made"),
//!   other => panic!("expected PinNotFound, got {other:?}"),
//! }
//! # Ok(())
//! # }
//! ```

use std::path::PathBuf;

use crate::key::Key;

/// A boxed error returned by a producer closure: any error type converts into it with `?`.
///
/// A producer that returns a [`StoreError`] inside it keeps its identity: [`StoreError::Cancelled`] comes back as
/// itself, anything else is wrapped in [`StoreError::Producer`].
pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Everything that can go wrong in the store.
///
/// The [`Display`](std::fmt::Display) form of each variant is a complete sentence fit for a user; [`std::error::Error::source`]
/// gives the underlying error where there is one.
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
  /// A file name the operating system's file browser writes (`.DS_Store`, `._*`, `Thumbs.db`, `desktop.ini`); the
  /// store ignores those names in a published artifact, so it never lets a producer use one.
  #[error("artifact path {0:?} uses a name the OS file browser writes (.DS_Store, ._*, Thumbs.db, desktop.ini)")]
  ReservedPath(String),
  /// A producer left something in its staging directory that is neither a regular file nor a directory (a symbolic
  /// link, a FIFO, a socket or a device). The manifest could not describe it and the remote tier would not copy it,
  /// so the store refuses to publish it rather than leave it out.
  #[error("artifact path {0:?} is not a regular file or directory (a symbolic link, FIFO, socket or device)")]
  SpecialFile(String),
  /// Garbage collection could not read every manifest or pin, so it cannot tell what is reachable.
  #[error("garbage collection refused: {0}; run `the store verify` or fix the pin, then try again")]
  GcRefused(String),
  /// No pin of this name exists.
  #[error("no pin named {0:?}")]
  PinNotFound(String),
  /// A pin name contained characters other than letters, digits, `-`, `_` and `.`.
  #[error("invalid pin name {0:?}: use letters, digits, '-', '_' and '.'")]
  InvalidPinName(String),
  /// No store root was given, `THE_STORE` is unset, and no thought-embeddings workspace encloses the current
  /// directory, the executable or the registered anchor.
  #[error(
    "no store root given: run inside a thought-embeddings workspace (its res/store is the default), name a root, or set THE_STORE"
  )]
  NoDefaultRoot,
  /// `THE_STORE` held a relative path, which would name a different store in every directory.
  #[error("THE_STORE must be an absolute path, not {0:?}")]
  RelativeStoreEnv(PathBuf),
  /// A remote tier was named by a relative path, which would name a different place in every directory.
  #[error("the remote tier must be an absolute path, not {0:?}")]
  RelativeRemote(PathBuf),
  /// A remote tier's root does not exist (an unmounted drive, say); it is never created on local disk.
  #[error("the remote tier {0} does not exist or is not a directory: mount it, or create it first")]
  RemoteMissing(PathBuf),
  /// Work was cancelled through a [`Cancel`](crate::Cancel); nothing was published.
  #[error("cancelled")]
  Cancelled,
  /// A producer supplied a file entry that does not match what it left in staging.
  #[error("producer for {key} supplied a wrong entry for {path:?}: {reason}")]
  Prehashed {
    /// The artifact being produced.
    key: Key,
    /// The entry's path, relative to the artifact.
    path: String,
    /// What did not match.
    reason: &'static str,
  },
  /// An NPY file is malformed, or is not of the requested type.
  #[error("NPY file {path}: {reason}")]
  Npy {
    /// The file.
    path: PathBuf,
    /// What is wrong with it.
    reason: String,
  },
  /// A source file changed while it was being fingerprinted.
  #[error("source {0} changed while it was being hashed")]
  SourceChanged(PathBuf),
}

/// Attaches a path to an I/O error, for `map_err`.
///
/// # Arguments
///
/// * `path` - the file or directory the failed operation touched; moved into the error.
pub(crate) fn io(path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> StoreError {
  let path = path.into();
  move |source| StoreError::Io { path, source }
}

/// Attaches a path to a JSON error, for `map_err`.
///
/// # Arguments
///
/// * `path` - the JSON file being read or written; moved into the error.
pub(crate) fn json(path: impl Into<PathBuf>) -> impl FnOnce(serde_json::Error) -> StoreError {
  let path = path.into();
  move |source| StoreError::Json { path, source }
}

#[cfg(test)]
mod tests {
  use std::error::Error as _;

  use super::*;

  #[test]
  fn io_and_json_errors_name_their_path_and_keep_their_source() {
    let error = io("/some/file")(std::io::Error::new(std::io::ErrorKind::NotFound, "gone"));
    assert_eq!(error.to_string(), "I/O error at /some/file: gone");
    assert!(error.source().is_some_and(|source| source.to_string() == "gone"));

    let parse = serde_json::from_str::<u32>("x").map(|_| ()).map_err(json("/m.json"));
    let Err(error) = parse else { panic!("x is not JSON") };

    assert!(error.to_string().starts_with("JSON error at /m.json: "), "{error}");
    assert!(error.source().is_some());
  }

  #[test]
  fn a_store_error_crosses_threads_and_boxes_into_a_producer_error() {
    fn send_sync<T: Send + Sync + 'static>() {}
    send_sync::<StoreError>();

    let boxed: BoxError = StoreError::Cancelled.into();
    assert_eq!(boxed.to_string(), "cancelled");
    assert!(boxed.downcast::<StoreError>().is_ok());
  }
}
