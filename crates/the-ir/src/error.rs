//! Errors of the intermediate representation: one [`IrError`] for writing and reading every IR artifact.

use std::path::{Path, PathBuf};

use the_store::StoreError;

/// Everything that can go wrong while writing or reading the IR.
///
/// Every variant names where it happened (an artifact directory, a file, or a stand-in such as `text table` for
/// an in-memory structure), so a message read in a log leads to the file.
///
/// # Examples
///
/// ```
/// use the_ir::IrError;
///
/// let error = IrError::invalid("/tmp/rec", "span 3 leaves its part");
/// assert_eq!(error.to_string(), "invalid IR at /tmp/rec: span 3 leaves its part");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum IrError {
  /// The store failed: an NPY file could not be created, written, mapped, or viewed as the requested dtype.
  #[error(transparent)]
  Store(#[from] StoreError),
  /// A filesystem operation (reading a JSON file, writing one, creating a folder, copying a part) failed.
  #[error("cannot read or write {path}")]
  Io {
    /// The path the operation was on.
    path: PathBuf,
    /// The operating system's error.
    source: std::io::Error,
  },
  /// A JSON file could not be parsed or serialised.
  ///
  /// The file is a recording's [`RECORDING_JSON`](crate::layout::RECORDING_JSON) or a dataset's
  /// [`DATASET_JSON`](crate::layout::DATASET_JSON).
  #[error("cannot read or write {path} as JSON")]
  Json {
    /// The file involved.
    path: PathBuf,
    /// The parser's or serialiser's error, with line and column for a parse.
    source: serde_json::Error,
  },
  /// A writer was asked for something the IR cannot hold, or an artifact read back breaks an invariant.
  #[error("invalid IR at {at}: {reason}")]
  Invalid {
    /// Where the invariant broke: the artifact or writer directory.
    ///
    /// A value in memory has no directory, so it is named by a stand-in such as `text table` or `requirement`.
    at: PathBuf,
    /// What is wrong, in words that name the offending row, stream or value.
    reason: String,
  },
  /// An artifact was written by another version of the IR; it must be lowered again, never reinterpreted.
  #[error("{at} holds IR version {found}, but this build reads version {expected}; build the dataset again")]
  Version {
    /// The artifact directory.
    at: PathBuf,
    /// The version the artifact records.
    found: u32,
    /// The version this build reads ([`IR_VERSION`](crate::IR_VERSION)).
    expected: u32,
  },
  /// Two different texts (or one text at two levels) hash to the same [`ContentId`](crate::ContentId).
  ///
  /// When `first` and `second` are the same text, the levels differ, and the message says so.
  #[error(
    "content id {id:016x} names both {first:?} and {second:?}{}",
    if first == second { " at two levels" } else { "" }
  )]
  Collision {
    /// The shared id.
    id: u64,
    /// The text the table held first.
    first: String,
    /// The text that collided with it.
    second: String,
  },

  /// A pin names an artifact the store no longer holds: built once, then lost.
  ///
  /// The artifact is gone, or was quarantined after it failed verification. A caller answers this differently from a
  /// dataset that was never built.
  #[error("pin {pin} names {key}, which the store no longer holds; build it again")]
  Lost {
    /// The pin's name.
    pin: String,
    /// The artifact it names.
    key: the_store::Key,
  },
}

impl IrError {
  /// An [`IrError::Invalid`]: the invariant `reason` describes broke at `at`.
  ///
  /// `at` is the artifact or writer directory, or a stand-in name such as `text table` for a value in memory.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::IrError;
  ///
  /// let IrError::Invalid { at, reason } = IrError::invalid("dir", "no spans") else { unreachable!() };
  /// assert_eq!((at.to_str(), reason.as_str()), (Some("dir"), "no spans"));
  /// ```
  pub fn invalid(at: impl AsRef<Path>, reason: impl Into<String>) -> Self {
    Self::Invalid {
      at: at.as_ref().to_path_buf(),
      reason: reason.into(),
    }
  }

  /// An [`IrError::Io`]: `source` happened while operating on the file or folder `path`.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::{Error, ErrorKind};
  ///
  /// let error = the_ir::IrError::io("a.json", Error::from(ErrorKind::NotFound));
  /// assert_eq!(error.to_string(), "cannot read or write a.json");
  /// ```
  pub fn io(path: impl AsRef<Path>, source: std::io::Error) -> Self {
    Self::Io {
      path: path.as_ref().to_path_buf(),
      source,
    }
  }
}

#[cfg(test)]
mod tests {
  use std::error::Error as _;

  use super::*;

  #[test]
  fn every_message_names_where_it_happened() {
    let io = IrError::io("x/recording.json", std::io::Error::other("disk on fire"));
    assert_eq!(io.to_string(), "cannot read or write x/recording.json");
    assert_eq!(
      the_store::WithCauses(&io).to_string(),
      "cannot read or write x/recording.json: disk on fire"
    );
    assert!(io.source().is_some(), "the cause stays reachable");

    let version = IrError::Version {
      at: PathBuf::from("art"),
      found: 2,
      expected: 3,
    };

    assert_eq!(
      version.to_string(),
      "art holds IR version 2, but this build reads version 3; build the dataset again"
    );

    let collision = IrError::Collision {
      id: 0xab,
      first: "x".to_owned(),
      second: "y".to_owned(),
    };

    assert_eq!(
      collision.to_string(),
      "content id 00000000000000ab names both \"x\" and \"y\""
    );

    let levels = IrError::Collision {
      id: 0xab,
      first: "x".to_owned(),
      second: "x".to_owned(),
    };

    assert_eq!(
      levels.to_string(),
      "content id 00000000000000ab names both \"x\" and \"x\" at two levels"
    );

    let json = serde_json::from_str::<u32>("{").err().map(|source| IrError::Json {
      path: PathBuf::from("d.json"),
      source,
    });

    assert!(json.is_some_and(|error| error.to_string() == "cannot read or write d.json as JSON"));

    let key = the_store::Key::from_bytes([0xab; 32]);

    let lost = IrError::Lost {
      pin: "dataset.demo".to_owned(),
      key,
    };

    assert_eq!(
      lost.to_string(),
      format!("pin dataset.demo names {key}, which the store no longer holds; build it again")
    );
  }
}
