//! The one error type of the helper crate, so a cell handles one `Result` whatever step failed.

use std::error::Error as _;
use std::fmt;

use the::train::error::TrainError;

/// What a helper call returns.
pub type NbResult<T> = Result<T, NbError>;

// `Debug` is written by hand below: a kernel can print the error of a failed `?` through `Debug`, and the derived
// form would show nested variant structs instead of the sentence and its causes.
/// Why a helper call failed.
#[derive(thiserror::Error)]
pub enum NbError {
  /// A figure was asked for rows that cannot be drawn honestly.
  #[error("figure: {0}")]
  Figure(String),

  /// Training, planning or evaluation failed.
  #[error(transparent)]
  Train(Box<TrainError>),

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

boxed_from!(Train(TrainError), Polars(polars::error::PolarsError),);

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
