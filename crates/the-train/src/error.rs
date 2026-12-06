//! The error type of the-train: one variant for each module's errors, and the errors of the crates below.

/// The errors of the-train.
///
/// Each module's error passes through unchanged, so its message is the one shown.
///
/// # Examples
///
/// ```
/// use the_train::{Recipe, error::TrainError};
///
/// let error = TrainError::from(Recipe::parse("budget = [").unwrap_err());
///
/// assert!(error.to_string().starts_with("the recipe is not valid TOML: "), "{error}");
/// assert!(!error.is_cancelled());
/// ```
#[derive(Debug, thiserror::Error)]
pub enum TrainError {
  /// An error of the `recipe` module.
  #[error(transparent)]
  Recipe(#[from] crate::recipe::RecipeError),

  /// An error of the `parts` module.
  #[error(transparent)]
  Parts(#[from] crate::parts::PartsError),

  /// An error of the `catalog` module.
  #[error(transparent)]
  Catalog(#[from] crate::catalog::CatalogError),

  /// An error of the `keys` module.
  #[error(transparent)]
  Keys(#[from] crate::keys::KeysError),

  /// An error of the `sampler` module.
  #[error(transparent)]
  Sampler(#[from] crate::sampler::SamplerError),

  /// An error of the `feed` module.
  #[error(transparent)]
  Feed(#[from] crate::feed::FeedError),

  /// An error of the `objective` module.
  #[error(transparent)]
  Objective(#[from] crate::objective::ObjectiveError),

  /// An error of the `optim` module.
  #[error(transparent)]
  Optim(#[from] crate::optim::OptimError),

  /// An error of the `lifecycle` module.
  #[error(transparent)]
  Lifecycle(#[from] crate::lifecycle::LifecycleError),

  /// An error of the `contrastive` module.
  #[error(transparent)]
  Contrastive(#[from] crate::contrastive::ContrastiveError),

  /// An error of the `guard` module.
  #[error(transparent)]
  Guard(#[from] crate::guard::GuardError),

  /// An error of the `evaluate` module.
  #[error(transparent)]
  Evaluate(#[from] crate::evaluate::EvaluateError),

  /// An error of the `plan` module.
  #[error(transparent)]
  Plan(#[from] crate::plan::PlanError),

  /// An error of the `export` module.
  #[error(transparent)]
  Export(#[from] crate::export::ExportError),

  /// An error of the `matrix` module.
  #[error(transparent)]
  Matrix(#[from] crate::matrix::MatrixError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Store(#[from] the_store::StoreError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  View(#[from] the_view::ViewError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Verdict(#[from] the_verdict::VerdictError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Compute(#[from] the_compute::error::ComputeError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Nn(#[from] the_nn::error::NnError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Runs(#[from] the_runs::error::RunsError),

  /// A wait on the async runtime gave no value (a cancelled wait is [`TrainError::Cancelled`] instead).
  #[error(transparent)]
  Io(the_io::IoError),

  /// The run was cancelled before it finished.
  #[error("cancelled")]
  Cancelled,
}

impl From<the_io::IoError> for TrainError {
  /// A cancelled wait is [`TrainError::Cancelled`], so a caller asking [`TrainError::is_cancelled`] sees it as one.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::error::TrainError;
  ///
  /// assert!(TrainError::from(the_io::IoError::Cancelled).is_cancelled());
  /// assert!(!TrainError::from(the_io::IoError::Closed).is_cancelled());
  /// ```
  fn from(error: the_io::IoError) -> Self {
    match error {
      the_io::IoError::Cancelled => Self::Cancelled,
      other => Self::Io(other),
    }
  }
}

impl TrainError {
  /// Whether this error is a cancellation rather than a failure.
  #[must_use]
  pub const fn is_cancelled(&self) -> bool {
    matches!(self, Self::Cancelled)
  }
}
