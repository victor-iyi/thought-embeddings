//! The errors of the text encoders and targets.

use std::path::PathBuf;

use burn::tensor::DType;
use the_compute::{ComputeError, FloatKind};
use the_formats::FormatsError;
use the_hub::HubError;
use the_store::StoreError;
use the_verdict::VerdictError;

/// The errors of the text encoders and targets.
///
/// A wrapper says its own context and leaves its cause to [`std::error::Error::source`]; print the chain with
/// [`the_store::WithCauses`] where only one line of text survives.
///
/// # Examples
///
/// ```
/// use the_text::TextError;
///
/// let error = TextError::NotFetched { name: "tiny-bert".into(), bytes: 4096 };
/// assert_eq!(
///   error.to_string(),
///   r#"4096 bytes of the files of model "tiny-bert" are not in the store; run `the models fetch tiny-bert` first"#
/// );
/// ```
#[derive(Debug, thiserror::Error)]
pub enum TextError {
  /// A file could not be read or written.
  #[error("cannot read or write {}", path.display())]
  Io {
    /// The path involved.
    path: PathBuf,
    /// The underlying error.
    source: std::io::Error,
  },

  /// A JSON file is not what its reader expects.
  #[error("{} is not the JSON its reader expects", path.display())]
  Json {
    /// The file.
    path: PathBuf,
    /// What the parser said.
    source: serde_json::Error,
  },

  /// A model's `config.json` names something this encoder does not implement, or lacks a field it reads.
  #[error("{} names something this encoder does not read: {reason}", path.display())]
  Config {
    /// The configuration file.
    path: PathBuf,
    /// What is refused.
    reason: String,
  },

  /// A model's files disagree with what its registry entry claims.
  #[error("the files of model {name:?} disagree with its registry entry: {reason}")]
  Spec {
    /// The entry.
    name: String,
    /// What disagrees.
    reason: String,
  },

  /// The entry's role or family has no encoder here.
  #[error("model {name:?} has no encoder here: {reason}")]
  Unsupported {
    /// The entry.
    name: String,
    /// Why it cannot be built.
    reason: String,
  },

  /// The model's files are not in the store.
  #[error("{bytes} bytes of the files of model {name:?} are not in the store; run `the models fetch {name}` first")]
  NotFetched {
    /// The entry.
    name: String,
    /// The size of what is missing.
    bytes: u64,
  },

  /// A tokeniser could not be read or could not encode a text.
  #[error("the tokeniser failed: {0}")]
  Tokenizer(String),

  /// The weights could not be read into the module.
  #[error("cannot load the weights in {}: {reason}", path.display())]
  Load {
    /// The weights file.
    path: PathBuf,
    /// What failed.
    reason: String,
  },

  /// Parameters of the module found no tensor in the weights.
  #[error("{} has no tensor for {} parameter(s): {}", path.display(), names.len(), names.join(", "))]
  MissingTensors {
    /// The weights file.
    path: PathBuf,
    /// The parameters without a tensor.
    names: Vec<String>,
  },

  /// The weights hold tensors the module does not use, beyond the ones a checkpoint may carry.
  #[error("{} holds {} tensor(s) that no parameter uses: {}", path.display(), names.len(), names.join(", "))]
  UnusedTensors {
    /// The weights file.
    path: PathBuf,
    /// The tensors left over.
    names: Vec<String>,
  },

  /// A parameter's dtype after loading is not the one asked for.
  #[error("parameter {name} is {} after loading, but {wanted} was asked for", crate::load::dtype_name(*found))]
  WrongDtype {
    /// The parameter.
    name: String,
    /// Its Burn element type.
    found: DType,
    /// The float type asked for.
    wanted: FloatKind,
  },

  /// A tensor or an artifact has a shape other than the one expected.
  #[error("{0}")]
  Shape(String),

  /// A parity reference is not readable, or the gate's inputs are inconsistent.
  #[error("cannot use the parity reference {}: {reason}", path.display())]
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
