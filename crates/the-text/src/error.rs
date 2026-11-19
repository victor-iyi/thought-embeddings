//! The errors of the text encoders and targets.

use std::path::PathBuf;

use the_compute::ComputeError;
use the_formats::FormatsError;
use the_hub::HubError;
use the_store::StoreError;
use the_verdict::VerdictError;

/// The errors of the text encoders and targets.
#[derive(Debug, thiserror::Error)]
pub enum TextError {
  /// A file could not be read or written.
  #[error("I/O error at {}: {source}", path.display())]
  Io {
    /// The path involved.
    path: PathBuf,
    /// The underlying error.
    source: std::io::Error,
  },

  /// A JSON file is not what its reader expects.
  #[error("{}: {source}", path.display())]
  Json {
    /// The file.
    path: PathBuf,
    /// What the parser said.
    source: serde_json::Error,
  },

  /// A model's `config.json` names something this encoder does not implement, or lacks a field it reads.
  #[error("{}: {reason}", path.display())]
  Config {
    /// The configuration file.
    path: PathBuf,
    /// What is refused.
    reason: String,
  },

  /// A model's files disagree with what its registry entry claims.
  #[error("model {name:?}: {reason}")]
  Spec {
    /// The entry.
    name: String,
    /// What disagrees.
    reason: String,
  },

  /// The entry's role or family has no encoder here.
  #[error("model {name:?}: {reason}")]
  Unsupported {
    /// The entry.
    name: String,
    /// Why it cannot be built.
    reason: String,
  },

  /// The model's files are not in the store.
  #[error("model {name:?}: {bytes} bytes of its files are not in the store; run `the models fetch {name}`")]
  NotFetched {
    /// The entry.
    name: String,
    /// The size of what is missing.
    bytes: u64,
  },

  /// A tokeniser could not be read or could not encode a text.
  #[error("tokeniser: {0}")]
  Tokenizer(String),

  /// The weights could not be read into the module.
  #[error("{}: {reason}", path.display())]
  Load {
    /// The weights file.
    path: PathBuf,
    /// What failed.
    reason: String,
  },

  /// Parameters of the module found no tensor in the weights.
  #[error("{}: {} parameter(s) found no tensor: {}", path.display(), names.len(), names.join(", "))]
  MissingTensors {
    /// The weights file.
    path: PathBuf,
    /// The parameters without a tensor.
    names: Vec<String>,
  },

  /// The weights hold tensors the module does not use, beyond the ones a checkpoint may carry.
  #[error("{}: {} tensor(s) are used by no parameter: {}", path.display(), names.len(), names.join(", "))]
  UnusedTensors {
    /// The weights file.
    path: PathBuf,
    /// The tensors left over.
    names: Vec<String>,
  },

  /// A parameter's dtype after loading is not the one asked for.
  #[error("parameter {name} is {found} after loading, {wanted} was asked for")]
  WrongDtype {
    /// The parameter.
    name: String,
    /// Its dtype.
    found: String,
    /// The dtype asked for.
    wanted: String,
  },

  /// A tensor or an artifact has a shape other than the one expected.
  #[error("{0}")]
  Shape(String),

  /// A parity reference is not readable, or the gate's inputs are inconsistent.
  #[error("parity reference {}: {reason}", path.display())]
  Reference {
    /// The reference file.
    path: PathBuf,
    /// What is wrong.
    reason: String,
  },

  /// The registry or a Hub file failed.
  #[error(transparent)]
  Hub(HubError),

  /// The store failed.
  #[error(transparent)]
  Store(StoreError),

  /// A text artifact could not be written or read.
  #[error(transparent)]
  Verdict(VerdictError),

  /// The device could not be resolved.
  #[error(transparent)]
  Compute(#[from] ComputeError),

  /// A weights container could not be read.
  #[error(transparent)]
  Formats(#[from] FormatsError),

  /// The work was cancelled; finished artifacts are kept and a rerun resumes after them.
  #[error("cancelled")]
  Cancelled,
}

impl TextError {
  /// An I/O failure at `path`.
  pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
    Self::Io {
      path: path.into(),
      source,
    }
  }

  /// A tokeniser failure, from the boxed error `tokenizers` returns.
  pub(crate) fn tokenizer(error: impl std::fmt::Display) -> Self {
    Self::Tokenizer(error.to_string())
  }

  /// Whether this is a cancellation, however the layer below reported it.
  #[must_use]
  pub const fn is_cancelled(&self) -> bool {
    matches!(self, Self::Cancelled)
  }
}

// A producer looks for the model's files only once it has to compute, so the fetch command can come back from inside
// the store's producer error; it is handed on as itself, the error a missing model always gives.
impl From<StoreError> for TextError {
  fn from(error: StoreError) -> Self {
    match error {
      StoreError::Cancelled => Self::Cancelled,
      StoreError::Producer { key, source } => match source.downcast::<Self>() {
        Ok(inner) if matches!(*inner, Self::NotFetched { .. } | Self::Cancelled) => *inner,
        Ok(inner) => Self::Store(StoreError::Producer { key, source: inner }),
        Err(source) => Self::Store(StoreError::Producer { key, source }),
      },
      other => Self::Store(other),
    }
  }
}

impl From<HubError> for TextError {
  fn from(error: HubError) -> Self {
    match error {
      HubError::Cancelled => Self::Cancelled,
      HubError::NotFetched { name, bytes, .. } => Self::NotFetched { name, bytes },
      other => Self::Hub(other),
    }
  }
}

impl From<VerdictError> for TextError {
  fn from(error: VerdictError) -> Self {
    if error.is_cancelled() {
      Self::Cancelled
    } else {
      Self::Verdict(error)
    }
  }
}
