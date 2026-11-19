//! Scalar names: a closed set of training diagnostics, so no retrieval-like number can be added without a code change.

use std::fmt;

use serde::{Deserialize, Serialize};

use crate::error::RunsError;

/// The names a scalar may have exactly.
const EXACT: [&str; 2] = ["lr", "scale"];

/// The prefixes a scalar's name may start with, each followed by a non-empty rest.
const PREFIXES: [&str; 4] = ["loss/", "grad/", "time/", "batch/"];

/// The name of a training diagnostic: `loss/*`, `lr`, `grad/*`, `scale`, `time/*` or `batch/*`.
///
/// # Examples
///
/// ```
/// use the_runs::event::ScalarName;
///
/// assert!(ScalarName::new("loss/total").is_ok());
/// assert!(ScalarName::new("rank_percentile").is_err(), "a retrieval number is never a scalar");
/// ```
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ScalarName(String);

impl ScalarName {
  /// A name of the closed set.
  ///
  /// # Errors
  ///
  /// [`RunsError::ScalarName`] for any other name.
  pub fn new(name: &str) -> Result<Self, RunsError> {
    let allowed = EXACT.contains(&name)
      || PREFIXES
        .iter()
        .any(|prefix| name.strip_prefix(prefix).is_some_and(|rest| !rest.is_empty()));

    if allowed {
      Ok(Self(name.to_owned()))
    } else {
      Err(RunsError::ScalarName(name.to_owned()))
    }
  }

  /// The name.
  #[must_use]
  pub fn as_str(&self) -> &str {
    &self.0
  }
}

impl TryFrom<String> for ScalarName {
  type Error = RunsError;

  fn try_from(name: String) -> Result<Self, Self::Error> {
    Self::new(&name)
  }
}

impl From<ScalarName> for String {
  fn from(name: ScalarName) -> Self {
    name.0
  }
}

impl fmt::Display for ScalarName {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(&self.0)
  }
}
