//! The one error type of the helper crate, so a cell handles one `Result` whatever step failed.

use std::error::Error as _;
use std::fmt;
use std::path::PathBuf;

use the::compute::ComputeError;
use the::hub::HubError;
use the::runs::RunsError;
use the::store::StoreError;
use the::train::error::TrainError;

/// What a helper call returns.
pub type NbResult<T> = Result<T, NbError>;

// `Debug` is written by hand below: a kernel can print the error of a failed `?` through `Debug`, and the derived
// form would show nested variant structs instead of the sentence and its causes.
/// Why a helper call failed.
#[derive(thiserror::Error)]
pub enum NbError {
  /// An environment variable that describes the session is missing or unusable.
  #[error("environment variable {name}: {reason}")]
  Env {
    /// The variable.
    name: &'static str,
    /// What is wrong with it.
    reason: String,
  },

  /// A run did not end with a record.
  #[error("run {run}: {reason}")]
  Run {
    /// The run's name or key.
    run: String,
    /// How it ended.
    reason: String,
  },

  /// A step refused on purpose: the sentence alone, shown as the cell's one line.
  #[error("{0}")]
  Stop(String),

  /// A figure was asked for rows that cannot be drawn honestly.
  #[error("figure: {0}")]
  Figure(String),

  /// A file could not be read or written.
  #[error("{path}: {source}")]
  Io {
    /// The file.
    path: PathBuf,
    /// The cause.
    source: std::io::Error,
  },

  /// The store failed.
  #[error(transparent)]
  Store(Box<StoreError>),

  /// Training, planning or evaluation failed.
  #[error(transparent)]
  Train(Box<TrainError>),

  /// Reading a run failed.
  #[error(transparent)]
  Runs(Box<RunsError>),

  /// The device could not be opened.
  #[error(transparent)]
  Compute(Box<ComputeError>),

  /// The model registry could not be read.
  #[error(transparent)]
  Hub(Box<HubError>),

  /// A frame could not be built or read.
  #[error(transparent)]
  Polars(Box<polars::error::PolarsError>),
}

// The system's errors are boxed, so `NbResult` stays small on every cell's happy path whichever error it can carry.
/// `From` for each boxed source, so `?` converts it.
macro_rules! boxed_from {
  ($($variant:ident($source:ty)),* $(,)?) => {
    $(
      impl From<$source> for NbError {
        fn from(error: $source) -> Self {
          Self::$variant(Box::new(error))
        }
      }
    )*
  };
}

boxed_from!(
  Store(StoreError),
  Train(TrainError),
  Runs(RunsError),
  Compute(ComputeError),
  Hub(HubError),
  Polars(polars::error::PolarsError),
);

impl NbError {
  /// An [`NbError::Io`] for `path`, as a closure for `map_err`.
  pub(crate) fn io(path: impl Into<PathBuf>) -> impl FnOnce(std::io::Error) -> Self {
    let path = path.into();

    move |source| Self::Io { path, source }
  }
}

impl fmt::Debug for NbError {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let mut said = self.to_string();
    let mut cause = self.source();

    // A message that already quotes its cause (`{path}: {source}`) does not print it twice.
    while let Some(error) = cause {
      let text = error.to_string();

      if !said.contains(&text) {
        said.push_str("\n  caused by: ");
        said.push_str(&text);
      }

      cause = error.source();
    }

    f.write_str(&said)
  }
}
