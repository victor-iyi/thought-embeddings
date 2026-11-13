//! Store errors: one enum, [`StoreError`], for everything the store can report.
//!
//! Every variant that concerns a file carries its path, so a message says where the problem is, not only what it was.

use std::path::{Path, PathBuf};

use crate::key::Key;
use crate::manifest::FORMAT;

/// A boxed error returned by a producer closure: any error type converts into it with `?`.
///
/// A producer that returns a [`StoreError`] inside it keeps its identity: [`StoreError::Cancelled`] comes back as
/// itself, anything else is wrapped in [`StoreError::Producer`].
///
/// # Examples
///
/// ```
/// use the_store::{BoxError, Determinism, Producer, Recipe, Store, StoreError};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let recipe = Recipe::new("demo.fails", Producer::built_in("doc-example", "1"));
///
/// // An I/O error, a parse error, a plain message: `?` and `.into()` turn each into a `BoxError`.
/// let produce = |_dir: &std::path::Path| -> Result<(), BoxError> {
///   let rows: u32 = "not a number".parse()?;
///   Err(format!("unreachable: {rows}").into())
/// };
///
/// match store.get_or_create(&recipe, Determinism::Exact, produce) {
///   Err(StoreError::Producer { key, source }) => {
///     assert_eq!(key, recipe.key());
///     assert_eq!(source.to_string(), "invalid digit found in string");
///   }
///   other => panic!("expected the producer's error, got {other:?}"),
/// }
/// # Ok(())
/// # }
/// ```
pub type BoxError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Everything that can go wrong in the store.
///
/// The [`Display`](std::fmt::Display) form of each variant is a complete sentence fit for a user;
/// [`std::error::Error::source`] gives the underlying error where there is one. Every variant that concerns a file
/// carries its path.
///
/// # Examples
///
/// Match on the variant to decide what to do; print the error to say what happened:
///
/// ```
/// use the_store::{Store, StoreError};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
///
/// match store.unpin("never-made") {
///   Err(error @ StoreError::PinNotFound(_)) => assert_eq!(error.to_string(), r#"no pin named "never-made""#),
///   other => panic!("expected PinNotFound, got {other:?}"),
/// }
/// # Ok(())
/// # }
/// ```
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
  /// A manifest was written in a format this build does not read (by a newer build, say). Not corruption: the
  /// artifact stays where it is, and the store does not serve it. A forced
  /// [`Store::verify`](crate::Store::verify) moves it aside.
  #[error("artifact {key} has a manifest in format {found}, and this build reads format {FORMAT}")]
  ManifestFormat {
    /// The artifact.
    key: Key,
    /// The format its manifest records.
    found: u32,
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
    "no store root given: run inside a thought-embeddings workspace (its res/store is the default), name a root, or \
     set THE_STORE"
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

// `map_err` builds its argument on every call, also when nothing failed, and these two sit on every read and write
// the store makes. So the path is only borrowed here, and copied into an owned one when there is an error to carry it.
/// Attaches the path a failed operation touched to its I/O error, for `map_err`.
pub(crate) fn io<P: AsRef<Path>>(path: P) -> impl FnOnce(std::io::Error) -> StoreError {
  move |source| StoreError::Io {
    path: path.as_ref().to_path_buf(),
    source,
  }
}

/// Attaches the path of the JSON file being read or written to a JSON error, for `map_err`.
pub(crate) fn json<P: AsRef<Path>>(path: P) -> impl FnOnce(serde_json::Error) -> StoreError {
  move |source| StoreError::Json {
    path: path.as_ref().to_path_buf(),
    source,
  }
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

  /// A path that counts how often it is looked at.
  struct Watched<'a>(&'a std::cell::Cell<usize>);

  impl AsRef<Path> for Watched<'_> {
    fn as_ref(&self) -> &Path {
      self.0.set(self.0.get() + 1);

      Path::new("/watched")
    }
  }

  #[test]
  fn the_path_is_not_touched_until_there_is_an_error_to_carry_it() {
    let looks = std::cell::Cell::new(0);

    let fine: Result<u8, StoreError> = Ok::<u8, std::io::Error>(1).map_err(io(Watched(&looks)));
    assert!(fine.is_ok());

    let parsed: Result<u8, StoreError> = serde_json::from_str::<u8>("1").map_err(json(Watched(&looks)));
    assert!(parsed.is_ok());

    assert_eq!(looks.get(), 0, "success costs no path");

    let failed: Result<u8, StoreError> = Err(std::io::Error::other("no")).map_err(io(Watched(&looks)));

    assert!(matches!(failed, Err(StoreError::Io { path, .. }) if path == Path::new("/watched")));
    assert_eq!(looks.get(), 1, "an error copies it once");
  }

  #[test]
  fn a_store_error_crosses_threads_and_boxes_into_a_producer_error() {
    fn send_sync<T: Send + Sync + 'static>() {}
    send_sync::<StoreError>();

    let boxed: BoxError = StoreError::Cancelled.into();
    assert_eq!(boxed.to_string(), "cancelled");
    assert!(boxed.downcast::<StoreError>().is_ok());
  }

  #[test]
  fn another_manifest_format_is_named_beside_the_one_this_build_reads() {
    let key = Key::from_bytes([0xab; 32]);
    let error = StoreError::ManifestFormat { key, found: 2 };

    assert_eq!(
      error.to_string(),
      format!("artifact {key} has a manifest in format 2, and this build reads format {FORMAT}")
    );

    assert!(error.to_string().ends_with("reads format 1"), "{error}");
  }

  #[test]
  fn a_message_wrapped_in_the_source_reads_as_one_sentence() {
    assert_eq!(
      StoreError::NoDefaultRoot.to_string(),
      concat!(
        "no store root given: run inside a thought-embeddings workspace (its res/store is the default), ",
        "name a root, or set THE_STORE"
      )
    );
  }
}
