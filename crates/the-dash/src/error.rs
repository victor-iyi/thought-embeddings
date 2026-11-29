//! The error type of the-dash: one variant for each module's errors, and the errors of the crates below.

/// The errors of the-dash.
///
/// # Examples
///
/// ```
/// use the_dash::error::DashError;
/// use the_dash::snapshot::SnapshotError;
///
/// let error = DashError::from(SnapshotError::Empty);
///
/// assert_eq!(error.to_string(), "the selection names no run; name at least one");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum DashError {
  /// An error of the `http` module.
  #[error(transparent)]
  Http(#[from] crate::http::HttpError),

  /// An error of the `api` module.
  #[error(transparent)]
  Api(#[from] crate::api::ApiError),

  /// An error of the `stream` module.
  #[error(transparent)]
  Stream(#[from] crate::stream::StreamError),

  /// An error of the `control` module.
  #[error(transparent)]
  Control(#[from] crate::control::ControlError),

  /// An error of the `probe` module.
  #[error(transparent)]
  Probe(#[from] crate::probe::ProbeError),

  /// An error of the `snapshot` module.
  #[error(transparent)]
  Snapshot(#[from] crate::snapshot::SnapshotError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Store(#[from] the_store::StoreError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Runs(#[from] the_runs::error::RunsError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Verdict(#[from] the_verdict::VerdictError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Hub(#[from] the_hub::error::HubError),

  /// The run was cancelled before it finished.
  #[error("cancelled")]
  Cancelled,
}

impl DashError {
  /// Whether this error is a cancellation rather than a failure.
  #[must_use]
  pub const fn is_cancelled(&self) -> bool {
    matches!(self, Self::Cancelled)
  }
}
