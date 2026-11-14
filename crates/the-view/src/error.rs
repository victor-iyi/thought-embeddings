//! Errors of the views: one [`ViewError`] for building and reading every view.

use the_ir::{Capability, IrError};
use the_store::{Key, StoreError};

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
/// assert_eq!(error.to_string(), "dataset demo lacks neural.fixation");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ViewError {
  /// THE-IR could not be read, or holds something a view cannot use.
  #[error(transparent)]
  Ir(#[from] IrError),

  /// The store failed.
  #[error(transparent)]
  Store(#[from] StoreError),

  /// No dataset with this id is pinned in the store.
  #[error("dataset {0} is not built in this store")]
  NotBuilt(String),

  /// The dataset lacks capabilities the view needs; nothing was computed.
  #[error("dataset {dataset} lacks {}", names(missing))]
  Unmet {
    /// The dataset id.
    dataset: String,
    /// The capabilities it lacks.
    missing: Vec<Capability>,
  },

  /// Some selected recordings have no stream of this name; nothing was computed.
  #[error("stream {stream} is missing from {} recording(s): {}", recordings.len(), recordings.join(", "))]
  NoStream {
    /// The stream asked for.
    stream: String,
    /// The recordings without it, as `subject/task`.
    recordings: Vec<String>,
  },

  /// A fit was applied in another frame than the one it was fitted in.
  #[error("the fit was made in frame {fitted}, not in this frame ({frame})")]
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

/// Capability names, comma-separated, for messages.
fn names(capabilities: &[Capability]) -> String {
  capabilities
    .iter()
    .map(|capability| capability.name())
    .collect::<Vec<_>>()
    .join(", ")
}
