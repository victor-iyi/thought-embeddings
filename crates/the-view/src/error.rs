//! Errors of the views: one [`ViewError`] for building and reading every view.

use the_ir::{Capability, IrError};
use the_store::{BoxError, Key, StoreError};

/// Everything that can go wrong while building or reading a view.
///
/// A view that cannot run on a dataset is refused before any work, naming what is missing.
///
/// # Examples
///
/// ```
/// use the_ir::Capability;
/// use the_view::ViewError;
///
/// let error = ViewError::Unmet { dataset: "demo".into(), missing: vec![Capability::NeuralFixation] };
/// assert_eq!(error.to_string(), "dataset demo lacks neural.fixation, which this view needs");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ViewError {
  /// THE-IR could not be read, or holds something a view cannot use.
  #[error(transparent)]
  Ir(#[from] IrError),

  /// The store failed.
  #[error(transparent)]
  Store(StoreError),

  /// The build was cancelled; what finished stays in the store and a rerun resumes from it.
  #[error("the build was cancelled")]
  Cancelled,

  /// No dataset with this id is pinned in the store.
  #[error("dataset {0} is not built in this store")]
  NotBuilt(String),

  /// The dataset lacks capabilities the view needs; nothing was computed.
  #[error("dataset {dataset} lacks {}, which this view needs", names(missing))]
  Unmet {
    /// The dataset id.
    dataset: String,
    /// The capabilities it lacks.
    missing: Vec<Capability>,
  },

  /// Some selected recordings have no stream of this name; nothing was computed.
  #[error(
    "stream {stream} is missing from {} recording(s): {}; choose a stream every selected recording has",
    recordings.len(),
    recordings.join(", ")
  )]
  NoStream {
    /// The stream asked for.
    stream: String,
    /// The recordings without it, as `subject/task`.
    recordings: Vec<String>,
  },

  /// A fit was applied in another frame than the one it was fitted in.
  #[error("the fit was made in frame {fitted}, but is applied in frame {frame}; fit it again in this frame")]
  Frame {
    /// The frame the fit was made in.
    fitted: Key,
    /// The frame it was applied in.
    frame: Key,
  },

  /// The view's request cannot be met as stated (an empty window, a task the dataset does not have).
  #[error("{0}")]
  Request(String),
}

// A cancellation the store reports and one a build raises itself are the same event for the caller.
impl From<StoreError> for ViewError {
  fn from(error: StoreError) -> Self {
    match error {
      StoreError::Cancelled => Self::Cancelled,
      other => Self::Store(other),
    }
  }
}

impl ViewError {
  /// Whether the build stopped because its [`Cancel`](the_store::Cancel) fired, not because anything failed.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_view::ViewError;
  ///
  /// assert!(ViewError::Cancelled.is_cancelled());
  /// assert!(!ViewError::Request("no".into()).is_cancelled());
  /// ```
  #[must_use]
  pub fn is_cancelled(&self) -> bool {
    matches!(self, Self::Cancelled)
  }
}

// The store reports a producer's cancellation only when it is its own error type.
/// A build's error as a store producer's error, a cancellation as [`StoreError::Cancelled`].
pub(crate) fn box_error(error: ViewError) -> BoxError {
  if error.is_cancelled() {
    Box::new(StoreError::Cancelled)
  } else {
    Box::new(error)
  }
}

/// Capability names, comma-separated, for messages.
fn names(capabilities: &[Capability]) -> String {
  capabilities
    .iter()
    .map(|capability| capability.name())
    .collect::<Vec<_>>()
    .join(", ")
}
