//! [`LensError`]: what a read-out of a trained space can fail with.

use std::path::PathBuf;

use the_runs::RunsError;
use the_store::{Key, StoreError};
use the_verdict::VerdictError;

/// What can go wrong reading out a trained space.
///
/// # Examples
///
/// ```
/// use the_lens::LensError;
///
/// let error = LensError::NotApplicable("no test rows".into());
/// assert_eq!(error.to_string(), "not applicable: no test rows");
/// ```
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum LensError {
  /// The store failed.
  #[error(transparent)]
  Store(StoreError),
  /// A run's artifact (its labels) did not read or write; boxed, so every result of the lens stays small.
  #[error(transparent)]
  Runs(Box<RunsError>),
  /// A probe, a statistic or a report read failed.
  #[error(transparent)]
  Verdict(VerdictError),
  /// A JSON file did not read or write.
  #[error("{path}: {source}")]
  Json {
    /// The file.
    path: PathBuf,
    /// Why.
    source: serde_json::Error,
  },
  /// A file did not read or write.
  #[error("{path}: {source}")]
  Io {
    /// The file.
    path: PathBuf,
    /// Why.
    source: std::io::Error,
  },
  /// A stored artifact is not of the shape its kind promises.
  #[error("{kind} {key} is malformed: {reason}")]
  Malformed {
    /// The artifact.
    key: Key,
    /// Its kind.
    kind: &'static str,
    /// What is wrong.
    reason: String,
  },
  /// The read-out does not apply to these rows.
  #[error("not applicable: {0}")]
  NotApplicable(String),
  /// Two spaces compared do not index the same readings, so their rows cannot be matched.
  #[error("unmatched: {0}")]
  Unmatched(String),
  /// The caller's cancel fired.
  #[error("cancelled")]
  Cancelled,
}

// A cancel is one variant whichever crate noticed it, so a caller matches it once.
impl From<StoreError> for LensError {
  fn from(error: StoreError) -> Self {
    match error {
      StoreError::Cancelled => Self::Cancelled,
      other => Self::Store(other),
    }
  }
}

impl From<RunsError> for LensError {
  fn from(error: RunsError) -> Self {
    match error {
      RunsError::Store(StoreError::Cancelled) => Self::Cancelled,
      other => Self::Runs(Box::new(other)),
    }
  }
}

impl From<VerdictError> for LensError {
  fn from(error: VerdictError) -> Self {
    match error {
      VerdictError::Cancelled => Self::Cancelled,
      other => Self::Verdict(other),
    }
  }
}
