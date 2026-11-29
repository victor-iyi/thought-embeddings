//! Errors of the ingest engine and of the adapters it runs.
//!
//! One type, [`IngestError`], serves both, so an adapter's errors need no conversion inside the engine. A
//! cancellation is [`IngestError::Cancelled`], or a wrapped [`StoreError::Cancelled`]; [`IngestError::is_cancelled`]
//! tells either.
//!
//! # Examples
//!
//! ```
//! use the_adapter::IngestError;
//!
//! let error = IngestError::io("missing.mat", std::io::ErrorKind::NotFound.into());
//! assert_eq!(error.to_string(), "cannot read or write missing.mat");
//! assert!(!error.is_cancelled());
//! ```

use std::path::{Path, PathBuf};

use the_store::{Key, StoreError};

use crate::mat::MatError;

/// Everything that can go wrong while ingesting.
///
/// An adapter raises only a few of these. [`IngestError::Unrecognised`] is for a source file that is not what the
/// dataset should hold, [`IngestError::Layout`] for a native artifact that does not hold together,
/// [`IngestError::Vendored`] for vendored data that does not parse, [`IngestError::Io`] and [`IngestError::Json`]
/// for files it reads or writes itself, and [`IngestError::Cancelled`] when its [`Job`](crate::Job) says so. The
/// errors of the readers and writers it calls ([`IngestError::Mat`], [`IngestError::Mat73`],
/// [`IngestError::Store`], [`IngestError::Ir`]) convert with `?`. Every other variant is the engine's.
///
/// A wrapper says its own context and leaves its cause to [`std::error::Error::source`]; print the chain with
/// [`the_store::WithCauses`] where only one line of text survives.
///
/// # Examples
///
/// ```
/// use the_adapter::IngestError;
/// use the_store::WithCauses;
///
/// let error = IngestError::NotBuilt("zuco1".into());
/// assert_eq!(
///   error.to_string(),
///   r#"dataset "zuco1" has no source index yet; run `the ingest build --dataset zuco1` first"#
/// );
///
/// let io = IngestError::io("S1.mat", std::io::Error::other("disk full"));
/// assert_eq!(WithCauses(&io).to_string(), "cannot read or write S1.mat: disk full");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum IngestError {
  /// A MAT file could not be read.
  #[error(transparent)]
  Mat(#[from] MatError),
  /// A MAT v7.3 (HDF5) file could not be read.
  #[error(transparent)]
  Mat73(#[from] crate::mat73::Mat73Error),
  /// The store failed.
  #[error(transparent)]
  Store(#[from] StoreError),
  /// The intermediate representation refused a lowering or could not be written or read.
  #[error(transparent)]
  Ir(#[from] the_ir::IrError),
  /// A filesystem operation failed.
  #[error("cannot read or write {path}")]
  Io {
    /// The path involved.
    path: PathBuf,
    /// The underlying error.
    source: std::io::Error,
  },
  /// JSON could not be read or written.
  #[error("cannot read or write {path} as JSON")]
  Json {
    /// The file involved.
    path: PathBuf,
    /// The underlying error.
    source: serde_json::Error,
  },
  /// A file reads in its format but is not what the adapter expects of its dataset's source.
  #[error("{path} is not what this dataset expects: {reason}")]
  Unrecognised {
    /// The file.
    path: PathBuf,
    /// What is missing or unexpected.
    reason: String,
  },
  /// A native artifact does not hold together (a reference out of range, a size that disagrees with its dims).
  #[error("the native artifact at {dir} does not hold together: {reason}")]
  Layout {
    /// The artifact directory.
    dir: PathBuf,
    /// What is inconsistent.
    reason: String,
  },
  /// The source folder holds none of the files the adapter recognises.
  #[error("found no {dataset} source files ({expected}) in {}; put the dataset's files there", dir.display())]
  NoUnits {
    /// The dataset.
    dataset: String,
    /// The folder searched.
    dir: PathBuf,
    /// What the adapter looks for.
    expected: &'static str,
  },
  /// A folder-naming environment variable holds a relative path.
  #[error("{var} must be an absolute path, not {}", path.display())]
  RelativeEnv {
    /// The variable.
    var: &'static str,
    /// Its value.
    path: PathBuf,
  },
  /// No folder was given, its environment variable is unset, and the workspace's `res/` has none.
  #[error("no {what} folder found: pass one, set {var}, or put it at {}", tried.as_ref().map_or_else(|| "res/ in a thought-embeddings workspace".to_owned(), |path| path.display().to_string()))]
  NoDefault {
    /// What was looked for.
    what: &'static str,
    /// The environment variable that names it.
    var: &'static str,
    /// The folder tried under the workspace's `res/`, if a workspace root was found.
    tried: Option<PathBuf>,
  },
  /// No source index of the dataset is pinned yet.
  #[error("dataset {0:?} has no source index yet; run `the ingest build --dataset {0}` first")]
  NotBuilt(String),
  /// Work was cancelled; finished files are kept and a rerun resumes after them.
  #[error("cancelled")]
  Cancelled,
  /// Some units failed; the others were published.
  #[error("{} of {total} units failed, and the others were published: {}", failures.len(), failures.iter().map(|(n, e)| format!("{n}: {e}")).collect::<Vec<_>>().join("; "))]
  Files {
    /// Units attempted.
    total: usize,
    /// (unit name, error) for each failure.
    failures: Vec<(String, String)>,
  },
  /// The source index has units whose parity is unchecked or failed; later phases read only a verified source.
  #[error(
    "the source is not verified: {} unchecked, {} failed parity{}; run `the ingest verify` first",
    unchecked.len(),
    failed.len(),
    if failed.is_empty() { String::new() } else { format!(" ({})", failed.join(", ")) }
  )]
  Unverified {
    /// Units with no parity check yet.
    unchecked: Vec<String>,
    /// Units whose parity check failed.
    failed: Vec<String>,
  },
  /// A parity check left units without a reference digest, or with a parity that failed.
  #[error("{}", incomplete_parity(*total, missing, failed))]
  ParityIncomplete {
    /// Units of the source.
    total: usize,
    /// Units the reference folder holds no digest for.
    missing: Vec<String>,
    /// Units whose parity failed, in this check or in an earlier one that was not repeated.
    failed: Vec<String>,
  },
  /// A parity state other than `unchecked`, `pass` or `fail`.
  #[error("unknown parity state {0:?}; expected one of unchecked, pass, fail")]
  UnknownParityState(String),
  /// The reference digest directory cannot be used.
  #[error("cannot use the reference digests at {dir}: {reason}")]
  NoReferences {
    /// The directory given.
    dir: PathBuf,
    /// Why it cannot be used.
    reason: String,
  },
  /// A reference digest was computed from another source file than the one indexed.
  #[error(
    "the reference digest for {file} was computed from source {theirs}, but the indexed source is {ours} (as {sidecar} \
     records); make the reference again from the indexed source"
  )]
  StaleReference {
    /// The unit.
    file: String,
    /// The reference's source sidecar.
    sidecar: PathBuf,
    /// The source hash the sidecar names.
    theirs: Key,
    /// The indexed source hash.
    ours: Key,
  },
  /// An artifact an index names is gone from the store.
  #[error("artifact {0}, named by an index, is not in the store; build the dataset again")]
  MissingArtifact(Key),
  /// A dataset id no adapter implements.
  #[error("no adapter reads dataset {dataset:?}; implemented: {}", implemented.join(", "))]
  UnknownDataset {
    /// The id asked for.
    dataset: String,
    /// The ids that are implemented.
    implemented: &'static [&'static str],
  },
  /// A vendored resource (a montage table, say) does not parse: a bug in the code, not in the data.
  #[error("the vendored {what} is malformed, a bug in this build: {reason}")]
  Vendored {
    /// The resource.
    what: &'static str,
    /// What is wrong.
    reason: String,
  },
  /// A pin names an index artifact that is gone or failed verification (and was quarantined).
  #[error("the pinned index {0} is gone from the store or failed verification; build the dataset again")]
  LostIndex(Key),
  /// The dataset's native parse has no independent reader to check it against.
  #[error("dataset {0:?} has no independent reader to check its parse against")]
  NoParity(String),
  /// The dataset names no remote source to fetch from.
  #[error("dataset {0:?} has no remote source to fetch from; put its files in its source folder")]
  NoRemote(String),
  /// A download failed.
  #[error("cannot fetch {url}: {reason}")]
  Fetch {
    /// What was fetched.
    url: String,
    /// Why it failed.
    reason: String,
  },
  /// A blocking call made on a thread where waiting could stall or deadlock: an async runtime's worker, or a rayon
  /// worker. Its async form runs there instead.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::IngestError;
  ///
  /// let error = IngestError::WrongThread { use_instead: "the_ingest::fetch_async" };
  /// assert_eq!(error.to_string(), "this call cannot run on this thread; use the_ingest::fetch_async");
  /// ```
  #[error("this call cannot run on this thread; use {use_instead}")]
  WrongThread {
    /// The call to use on such a thread.
    use_instead: &'static str,
  },
  /// A downloaded file's bytes do not match the checksum its source publishes.
  #[error(
    "{} is damaged: its {algorithm} is {actual}, but the source publishes {expected}; fetch it again",
    path.display()
  )]
  Checksum {
    /// The file.
    path: PathBuf,
    /// The checksum's algorithm.
    algorithm: &'static str,
    /// The published checksum.
    expected: String,
    /// The checksum of the bytes received.
    actual: String,
  },
}

impl IngestError {
  /// An [`IngestError::Io`] at `path`: the shorthand every `map_err` on a filesystem call uses.
  ///
  /// # Arguments
  ///
  /// * `path` - The file or folder the operation was on; copied into the error.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::path::Path;
  ///
  /// use the_adapter::IngestError;
  ///
  /// let error = IngestError::io("a/b.mat", std::io::ErrorKind::PermissionDenied.into());
  /// assert!(matches!(&error, IngestError::Io { path, .. } if path == Path::new("a/b.mat")));
  /// ```
  pub fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
    Self::Io {
      path: path.as_ref().to_path_buf(),
      source,
    }
  }

  /// Whether this is a cancellation, the adapter's own or the store's.
  ///
  /// The adapter's is [`IngestError::Cancelled`]; the store's is [`StoreError::Cancelled`] wrapped in
  /// [`IngestError::Store`]. A caller reports either as "cancelled", not as a failure.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::IngestError;
  /// use the_store::StoreError;
  ///
  /// assert!(IngestError::Cancelled.is_cancelled());
  /// assert!(IngestError::Store(StoreError::Cancelled).is_cancelled());
  /// assert!(!IngestError::NotBuilt("zuco1".into()).is_cancelled());
  /// ```
  #[must_use]
  pub fn is_cancelled(&self) -> bool {
    matches!(self, Self::Cancelled | Self::Store(StoreError::Cancelled))
  }
}

/// The message of [`IngestError::ParityIncomplete`]: each reason that applies, in one sentence.
fn incomplete_parity(total: usize, missing: &[String], failed: &[String]) -> String {
  let mut reasons = Vec::new();

  if !missing.is_empty() {
    reasons.push(format!(
      "{} of {total} units have no reference digest: {}",
      missing.len(),
      missing.join(", ")
    ));
  }

  if !failed.is_empty() {
    reasons.push(format!("parity failed for {}", failed.join(", ")));
  }

  if reasons.is_empty() {
    return "the parity check left nothing unchecked or failed".to_owned();
  }

  reasons.join("; ")
}
