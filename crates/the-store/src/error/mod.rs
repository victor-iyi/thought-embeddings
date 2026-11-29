//! Store errors: one enum, [`StoreError`], for everything the store can report.
//!
//! Every variant that concerns a file carries its path, so a message says where the problem is, not only what it was.

use std::path::{Path, PathBuf};

pub use causes::WithCauses;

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
  #[error("cannot read or write {path}")]
  Io {
    /// The path the operation touched.
    path: PathBuf,
    /// The underlying error.
    source: std::io::Error,
  },
  /// A manifest or stamp could not be read or written as JSON.
  #[error("cannot read or write {path} as JSON")]
  Json {
    /// The file involved.
    path: PathBuf,
    /// The underlying error.
    source: serde_json::Error,
  },
  /// Recipe parameters could not be serialised.
  #[error("the recipe's parameters cannot be written as JSON")]
  Params {
    /// The underlying error.
    source: serde_json::Error,
  },
  /// Text that should have been a 64-character hex key was not.
  #[error("{0:?} is not a valid key: a key is 64 lowercase hex characters")]
  InvalidKey(String),
  /// A stored file no longer matches its manifest. The artifact has been quarantined.
  #[error("artifact {key} is corrupt: its file {path} does not match the manifest, so the artifact was set aside")]
  Corrupt {
    /// The artifact.
    key: Key,
    /// The file that failed verification, relative to the artifact.
    path: String,
  },
  /// A manifest was written in a format this build does not read (by a newer build, say). Not corruption: the
  /// artifact stays where it is, and the store does not serve it. A forced
  /// [`Store::verify`](crate::Store::verify) moves it aside.
  #[error("artifact {key} has manifest format {found}, but this build reads only format {FORMAT}")]
  ManifestFormat {
    /// The artifact.
    key: Key,
    /// The format its manifest records.
    found: u32,
  },
  /// The producer closure failed; nothing was published.
  #[error("cannot make artifact {key}")]
  Producer {
    /// The artifact being produced.
    key: Key,
    /// The producer's error.
    source: BoxError,
  },
  /// A producer declared deterministic gave two different outputs for one key.
  #[error(
    "the producer of {key} is not deterministic: this machine made output {local}, the remote tier holds {remote}"
  )]
  Nondeterministic {
    /// The artifact.
    key: Key,
    /// Output hash held locally.
    local: Key,
    /// Output hash held by the remote tier.
    remote: Key,
  },
  /// A file path was absolute, empty, or tried to leave its artifact (`..`).
  #[error("{0:?} is not a valid artifact path: use a relative path without '..'")]
  InvalidPath(String),
  /// A file name the operating system's file browser writes (`.DS_Store`, `._*`, `Thumbs.db`, `desktop.ini`); the
  /// store ignores those names in a published artifact, so it never lets a producer use one.
  #[error(
    "artifact path {0:?} uses a name the OS file browser writes (.DS_Store, ._*, Thumbs.db, desktop.ini); rename it"
  )]
  ReservedPath(String),
  /// A producer left something in its staging directory that is neither a regular file nor a directory (a symbolic
  /// link, a FIFO, a socket or a device). The manifest could not describe it and the remote tier would not copy it,
  /// so the store refuses to publish it rather than leave it out.
  #[error(
    "artifact path {0:?} is a symbolic link, FIFO, socket or device; an artifact holds only regular files and \
     folders"
  )]
  SpecialFile(String),
  /// Garbage collection could not read every manifest or pin, so it cannot tell what is reachable.
  #[error(
    "garbage collection stopped, since it cannot tell what is still in use: {0}; run `the store verify` or fix \
     the pin, then try again"
  )]
  GcRefused(String),
  /// No pin of this name exists.
  #[error("no pin named {0:?}")]
  PinNotFound(String),
  /// A pin name contained characters other than letters, digits, `-`, `_` and `.`.
  #[error("{0:?} is not a valid pin name: use letters, digits, '-', '_' and '.'")]
  InvalidPinName(String),
  /// No store root was given, `THE_STORE` is unset, and no thought-embeddings workspace encloses the current
  /// directory, the executable or the registered anchor.
  #[error(
    "no store folder given: run inside a thought-embeddings workspace (its res/store is the default), name a folder, \
     or set THE_STORE to an absolute path"
  )]
  NoDefaultRoot,
  /// Scratch space was asked for, but no thought-embeddings workspace encloses the current directory, the executable
  /// or the registered anchor, so there is no `res/tmp` to put it in.
  #[error("no scratch folder: run inside a thought-embeddings workspace, whose res/tmp holds the scratch")]
  NoWorkspace,
  /// `THE_STORE` held a relative path, which would name a different store in every directory.
  #[error("THE_STORE must be an absolute path, not {0:?}")]
  RelativeStoreEnv(PathBuf),
  /// A remote tier was named by a relative path, which would name a different place in every directory.
  #[error("the remote tier must be an absolute path, not {0:?}")]
  RelativeRemote(PathBuf),
  /// A remote tier's root does not exist (an unmounted drive, say); it is never created on local disk.
  #[error("the remote tier {0} does not exist or is not a folder: mount it, or create it first")]
  RemoteMissing(PathBuf),
  /// Work was cancelled through a [`Cancel`](crate::Cancel); nothing was published.
  #[error("cancelled")]
  Cancelled,
  /// A producer supplied a file entry that does not match what it left in staging.
  #[error("the producer of {key} gave a wrong entry for {path:?}: {reason}")]
  Prehashed {
    /// The artifact being produced.
    key: Key,
    /// The entry's path, relative to the artifact.
    path: String,
    /// What did not match.
    reason: &'static str,
  },
  /// An NPY file is malformed, or is not of the requested type.
  #[error("the NPY file {path} cannot be used: {reason}")]
  Npy {
    /// The file.
    path: PathBuf,
    /// What is wrong with it.
    reason: String,
  },
  /// A source file changed while it was being fingerprinted.
  #[error("source file {0} changed while it was being read; try again once nothing writes to it")]
  SourceChanged(PathBuf),
  /// A claim on a tier was renewed by an owner that no longer holds it: it lapsed and another owner took it over, or
  /// it was released. Not an I/O failure: the tier answered, and the answer is that the name is someone else's.
  #[error("{owner} no longer holds the claim on {name:?}: {} does", holder_name(holder.as_deref()))]
  ClaimLost {
    /// The name the claim was on.
    name: String,
    /// The owner that tried to renew it.
    owner: String,
    /// Who holds the name now: `None` when no one does, an empty name for a claim whose file does not read yet.
    holder: Option<String>,
  },
  /// A claim was made, renewed or released for an empty owner. An owner is a name unique to one worker; the empty
  /// one is how a tier reads a claim file whose owner is not written yet, so no claimer may use it.
  #[error("the claim on {name:?} names no owner; give each worker a name of its own, never an empty one")]
  EmptyClaimOwner {
    /// The name the claim was to be on.
    name: String,
  },
  /// A push was asked for a key the store holds no verified local copy of (a corrupt one has been quarantined).
  /// Nothing went to the tier, and trying again changes nothing until the key is produced or fetched.
  #[error("no verified local copy of {key} to push; make or fetch it first")]
  NothingToPush {
    /// The key that was to be pushed.
    key: Key,
  },
  /// A background upload to the remote tier failed; the local copy is complete.
  #[error(
    "cannot upload {key} to the remote tier ({failed} queued uploads failed before this flush); the local copy is \
     complete"
  )]
  Publisher {
    /// The key of the earliest queued upload that failed.
    key: Key,
    /// How many uploads queued before the flush failed, this one included.
    failed: usize,
    /// Why that upload failed.
    #[source]
    source: Box<StoreError>,
  },
}

/// Who a lost claim's name belongs to now, for the message of [`StoreError::ClaimLost`].
fn holder_name(holder: Option<&str>) -> &str {
  match holder {
    None => "no one",
    Some("") => "an owner not yet written",
    Some(owner) => owner,
  }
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

mod causes;

#[cfg(test)]
mod tests;
