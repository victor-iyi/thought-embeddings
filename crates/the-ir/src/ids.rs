//! The identifiers of the IR: a dataset, a subject, a task and a stream, each its own type so one is never passed
//! where another belongs.
//!
//! Each serialises as its bare text and reads any text back, so every file already in a store reads as it did.
//!
//! ```
//! use the_ir::{DatasetId, StreamName, SubjectId};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! const DEMO: DatasetId = DatasetId::from_static("demo");
//!
//! assert_eq!(DEMO.pin(), "dataset.demo");
//! assert_eq!(serde_json::to_string(&SubjectId::new("S01"))?, r#""S01""#);
//! assert!("ZuCo".parse::<DatasetId>().is_err() && "eeg".parse::<StreamName>().is_ok());
//! # Ok(())
//! # }
//! ```

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use the_store::{Id, InvalidId};

use crate::error::IrError;

/// What a dataset id may hold: one or more of `a` to `z`, `0` to `9`, `-` and `_`.
const fn dataset_slug(text: &str) -> Result<(), &'static str> {
  let bytes = text.as_bytes();

  if bytes.is_empty() {
    return Err("it is empty");
  }

  let mut at = 0;

  while at < bytes.len() {
    if !matches!(bytes[at], b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_') {
      return Err("only a-z, 0-9, '-' and '_' are allowed");
    }

    at += 1;
  }

  Ok(())
}

/// What a stream name may hold: one or more of `a` to `z`, `0` to `9` and `_`, so it is a safe folder name everywhere.
pub(crate) fn stream_slug(text: &str) -> Result<(), &'static str> {
  if !text.is_empty()
    && text
      .bytes()
      .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
  {
    Ok(())
  } else {
    Err("a stream name is one or more of a-z, 0-9 and '_'")
  }
}

/// The prefix of every pin naming a dataset's THE-IR index; the id follows it. A store shares these pins with its
/// tier, so a machine that shares the tier finds a dataset built on another one.
///
/// # Examples
///
/// ```
/// use the_ir::{DATASET_PIN, DatasetId};
///
/// assert_eq!(DatasetId::from_static("demo").pin(), format!("{DATASET_PIN}demo"));
/// assert_eq!("dataset.demo".strip_prefix(DATASET_PIN), Some("demo"));
/// assert!(the_store::is_shared_pin(&DatasetId::from_static("demo").pin()), "a tier shares it");
/// ```
pub const DATASET_PIN: &str = "dataset.";

// Read back unchecked (`transparent`), so a dataset in a store always opens; every way to make one in code checks it.
/// A dataset's id, such as `zuco1`: what every command, catalogue entry, folder and pin names a dataset by.
///
/// # Examples
///
/// ```
/// use the_ir::DatasetId;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let id: DatasetId = "alice-eeg".parse()?;
/// assert_eq!((id.as_str(), id.pin()), ("alice-eeg", "dataset.alice-eeg".to_owned()));
///
/// let refused = DatasetId::try_from("Alice EEG").unwrap_err();
/// assert_eq!(refused.to_string(), "invalid dataset id 'Alice EEG': only a-z, 0-9, '-' and '_' are allowed");
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Id)]
#[serde(transparent)]
#[id(validate = dataset_slug)]
pub struct DatasetId(Cow<'static, str>);

impl DatasetId {
  /// The id `id`, checked when the constant that holds it is built, so a bad literal fails the build.
  ///
  /// # Panics
  ///
  /// If `id` is not a dataset id. In a `const` that panic is a compile error; text read at run time goes through
  /// [`str::parse`] or `TryFrom` instead.
  #[must_use]
  pub const fn from_static(id: &'static str) -> Self {
    assert!(
      dataset_slug(id).is_ok(),
      "a dataset id is one or more of a-z, 0-9, '-' and '_'"
    );

    Self(Cow::Borrowed(id))
  }

  /// The pin naming this dataset's current THE-IR index: `dataset.<id>`.
  ///
  /// See the [`DatasetId`] example.
  #[must_use]
  pub fn pin(&self) -> String {
    format!("{DATASET_PIN}{self}")
  }
}

/// A subject's code, as the source gives it (`ZAB`, `S01`).
///
/// # Examples
///
/// ```
/// let subject = the_ir::SubjectId::new("ZAB");
/// assert_eq!(subject, "ZAB");
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Id)]
#[serde(transparent)]
pub struct SubjectId(String);

impl SubjectId {
  /// The subject `code`, taken as the source gives it.
  #[must_use]
  pub fn new(code: impl Into<String>) -> Self {
    Self(code.into())
  }
}

/// A task or condition, as the source names it (`NR`, `SR`, `listening`).
///
/// # Examples
///
/// ```
/// let task = the_ir::TaskId::new("NR");
/// assert_eq!(task.as_str(), "NR");
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Id)]
#[serde(transparent)]
pub struct TaskId(String);

impl TaskId {
  /// The task `name`, taken as the source gives it.
  #[must_use]
  pub fn new(name: impl Into<String>) -> Self {
    Self(name.into())
  }
}

// Read back unchecked; the reader checks every stream name of a recording again when it opens it.
/// A stream's name, unique in its recording (`eeg`, `meg`, `gaze`); it names the stream's folder.
///
/// # Examples
///
/// ```
/// use the_ir::StreamName;
///
/// assert!(StreamName::try_from("eeg").is_ok());
/// assert!(StreamName::try_from("EEG 1").is_err());
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Id)]
#[serde(transparent)]
#[id(validate = stream_slug)]
pub struct StreamName(String);

impl From<InvalidId> for IrError {
  /// An identifier refused in memory: [`IrError::Invalid`] at the identifier's kind.
  fn from(error: InvalidId) -> Self {
    Self::invalid(error.kind, error.to_string())
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  // Golden: each id is its bare text in recording.json, dataset.json and every recipe that carries one.
  #[test]
  fn every_id_serialises_as_its_bare_text_and_reads_any_text_back() -> serde_json::Result<()> {
    assert_eq!(serde_json::to_string(&DatasetId::from_static("zuco1"))?, r#""zuco1""#);
    assert_eq!(serde_json::to_string(&SubjectId::new("ZAB"))?, r#""ZAB""#);
    assert_eq!(serde_json::to_string(&TaskId::new("NR"))?, r#""NR""#);
    assert_eq!(serde_json::to_string(&StreamName::try_from("eeg").ok())?, r#""eeg""#);

    // Text no constructor would take still reads, so nothing already stored fails to open.
    assert_eq!(serde_json::from_str::<DatasetId>(r#""Odd_Id""#)?, "Odd_Id");
    assert_eq!(serde_json::from_str::<StreamName>(r#""EEG""#)?, "EEG");

    Ok(())
  }

  #[test]
  fn constructors_check_dataset_ids_and_stream_names() {
    for good in ["zuco1", "alice-eeg", "trial_cohort", "a"] {
      assert!(good.parse::<DatasetId>().is_ok(), "{good}");
    }

    for bad in ["", "ZuCo", "zu co", "../x", "dataset.zuco1"] {
      assert!(bad.parse::<DatasetId>().is_err(), "{bad:?}");
    }

    for bad in ["", "Eeg", "e-g", "a/b"] {
      assert!(bad.parse::<StreamName>().is_err(), "{bad:?}");
    }

    let error = IrError::from(DatasetId::try_from("Zu").unwrap_err());
    assert_eq!(
      error.to_string(),
      "invalid IR at dataset id: invalid dataset id 'Zu': only a-z, 0-9, '-' and '_' are allowed"
    );
  }

  #[test]
  fn ids_order_as_their_text() {
    let mut subjects = vec![SubjectId::new("b"), SubjectId::new("B"), SubjectId::new("a")];
    subjects.sort();

    assert_eq!(subjects, ["B", "a", "b"].map(SubjectId::new));
  }
}
