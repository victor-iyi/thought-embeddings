//! The error type of the-nn: one variant for each module's errors, and the errors of the crates below.

/// The errors of the-nn.
///
/// # Examples
///
/// ```
/// use the_nn::dropout::DropoutError;
/// use the_nn::error::NnError;
///
/// let error = NnError::from(DropoutError::Rate { rate: -0.1 });
///
/// assert_eq!(error.to_string(), "dropout rate -0.1 must be at least 0 and below 1");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum NnError {
  /// An error of the `config` module.
  #[error(transparent)]
  Config(#[from] crate::config::ConfigError),

  /// An error of the `batch` module.
  #[error(transparent)]
  Batch(#[from] crate::batch::BatchError),

  /// An error of the `precision` module.
  #[error(transparent)]
  Precision(#[from] crate::precision::PrecisionError),

  /// An error of the `blocks` module.
  #[error(transparent)]
  Blocks(#[from] crate::blocks::BlocksError),

  /// An error of the `dropout` module.
  #[error(transparent)]
  Dropout(#[from] crate::dropout::DropoutError),

  /// An error of the `init` module.
  #[error(transparent)]
  Init(#[from] crate::init::InitError),

  /// An error of the `harmonics` module.
  #[error(transparent)]
  Harmonics(#[from] crate::harmonics::HarmonicsError),

  /// An error of the `encoder` module.
  #[error(transparent)]
  Encoder(#[from] crate::encoder::EncoderError),

  /// An error of the `windowed` module.
  #[error(transparent)]
  Windowed(#[from] crate::windowed::WindowedError),

  /// An error of the `model` module.
  #[error(transparent)]
  Model(#[from] crate::model::ModelError),

  /// An error of the `cost` module.
  #[error(transparent)]
  Cost(#[from] crate::cost::CostError),

  /// An error of the `weights` module.
  #[error(transparent)]
  Weights(#[from] crate::weights::WeightsError),

  /// An error of the `onnx` module.
  #[error(transparent)]
  Onnx(#[from] crate::onnx::OnnxError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Store(#[from] the_store::StoreError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Compute(#[from] the_compute::error::ComputeError),

  /// An error of the store or of a crate below this one.
  #[error(transparent)]
  Formats(#[from] the_formats::error::FormatsError),

  /// The run was cancelled before it finished.
  #[error("cancelled")]
  Cancelled,
}

impl NnError {
  /// Whether this error is a cancellation rather than a failure.
  #[must_use]
  pub const fn is_cancelled(&self) -> bool {
    matches!(self, Self::Cancelled)
  }
}
