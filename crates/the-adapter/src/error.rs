//! Errors of the ingest pipeline.

use std::path::{Path, PathBuf};

use zte_store::{Key, StoreError};

use crate::mat::MatError;

/// Everything that can go wrong while ingesting.
#[derive(Debug, thiserror::Error)]
pub enum IngestError {
  /// A MAT file could not be read.
  #[error(transparent)]
  Mat(#[from] MatError),
  /// The store failed.
  #[error(transparent)]
  Store(#[from] StoreError),
  /// A filesystem operation failed.
  #[error("I/O error at {path}: {source}")]
  Io {
    /// The path involved.
    path: PathBuf,
    /// The underlying error.
    source: std::io::Error,
  },
  /// JSON could not be read or written.
  #[error("JSON error at {path}: {source}")]
  Json {
    /// The file involved.
    path: PathBuf,
    /// The underlying error.
    source: serde_json::Error,
  },
  /// The file is a MAT file but not a ZuCo results file.
  #[error("{path}: {reason}")]
  NotZuco {
    /// The file.
    path: PathBuf,
    /// What is missing.
    reason: String,
  },
  /// An L2 artifact does not hold together (a reference out of range, a size that disagrees with its dims).
  #[error("L2 artifact at {dir}: {reason}")]
  Layout {
    /// The artifact directory.
    dir: PathBuf,
    /// What is inconsistent.
    reason: String,
  },
  /// The corpus directory holds no `results<SUBJECT>_<TASK>.mat` file.
  #[error("no ZuCo results files (results<SUBJECT>_<TASK>.mat) in {0}")]
  NoFiles(PathBuf),
  /// A folder-naming environment variable holds a relative path.
  #[error("{var} must be an absolute path, not {}", path.display())]
  RelativeEnv {
    /// The variable.
    var: &'static str,
    /// Its value.
    path: PathBuf,
  },
  /// No folder was given, its environment variable is unset, and the checkout's `res/` has none.
  #[error("no {what} folder: pass one, set {var}, or put it at {}", tried.as_ref().map_or_else(|| "res/ in a zte-rs checkout".to_owned(), |path| path.display().to_string()))]
  NoDefault {
    /// What was looked for.
    what: &'static str,
    /// The environment variable that names it.
    var: &'static str,
    /// The checkout folder tried, if a checkout was found.
    tried: Option<PathBuf>,
  },
  /// No corpus index is pinned yet.
  #[error("no corpus index is pinned as {0:?}: run `zte-rs ingest parse` first")]
  NoCorpus(&'static str),
  /// Work was cancelled; finished files are kept and a rerun resumes after them.
  #[error("cancelled")]
  Cancelled,
  /// Some files failed; the others were published.
  #[error("{} of {total} files failed: {}", failures.len(), failures.iter().map(|(n, e)| format!("{n}: {e}")).collect::<Vec<_>>().join("; "))]
  Files {
    /// Files attempted.
    total: usize,
    /// (file name, error) for each failure.
    failures: Vec<(String, String)>,
  },
  /// The thread pool could not be built.
  #[error("cannot start {jobs} worker threads: {reason}")]
  Pool {
    /// Threads asked for.
    jobs: usize,
    /// Why not.
    reason: String,
  },
  /// The corpus index has files whose parity is unchecked or failed; later phases read only a verified corpus.
  #[error(
    "the corpus is not verified: {} unchecked, {} failed parity (run `zte-rs ingest verify --parity DIR`){}",
    unchecked.len(),
    failed.len(),
    if failed.is_empty() { String::new() } else { format!("; failed: {}", failed.join(", ")) }
  )]
  Unverified {
    /// Files with no parity check yet.
    unchecked: Vec<String>,
    /// Files whose parity check failed.
    failed: Vec<String>,
  },
  /// A parity state other than `unchecked`, `pass` or `fail`.
  #[error("unknown parity state {0:?}: expected 'unchecked', 'pass' or 'fail'")]
  UnknownParityState(String),
  /// The reference digest directory cannot be used.
  #[error("reference digests at {dir}: {reason}")]
  NoReferences {
    /// The directory given.
    dir: PathBuf,
    /// Why it cannot be used.
    reason: String,
  },
  /// A reference digest was computed from another source file than the one indexed.
  #[error("the reference for {file} was computed from source {theirs}, but the indexed source is {ours} ({sidecar})")]
  StaleReference {
    /// The corpus file.
    file: String,
    /// The reference's source sidecar.
    sidecar: PathBuf,
    /// The source hash the sidecar names.
    theirs: Key,
    /// The indexed source hash.
    ours: Key,
  },
  /// An artifact the corpus index names is gone from the store.
  #[error("artifact {0} named by the corpus index is not in the store")]
  MissingArtifact(Key),
  /// The `corpus` pin names an index artifact that is gone or failed verification (and was quarantined).
  #[error("the pinned corpus index {0} is gone from the store or failed verification; parse the corpus again")]
  LostIndex(Key),
}

impl IngestError {
  /// An I/O error at `path`.
  pub fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
    Self::Io {
      path: path.as_ref().to_path_buf(),
      source,
    }
  }

  /// Whether this is (or wraps) a cancellation.
  #[must_use]
  pub fn is_cancelled(&self) -> bool {
    matches!(self, Self::Cancelled | Self::Store(StoreError::Cancelled))
  }
}
