//! The errors of the model registry and the Hub fetches.

use std::path::PathBuf;

use the_ingest::IngestError;
use the_store::StoreError;

/// The errors of the model registry and the Hub fetches.
///
/// A wrapper says its own context and leaves its cause to [`std::error::Error::source`]; print the chain with
/// [`the_store::WithCauses`] where only one line of text survives.
///
/// # Examples
///
/// ```
/// use the_hub::HubError;
///
/// let error = HubError::Unpinned { name: "tiny".into(), path: "model.safetensors".into() };
/// assert_eq!(
///   error.to_string(),
///   r#"file "model.safetensors" of model "tiny" has no SHA-256 yet; run `the models pin tiny` first"#
/// );
/// ```
#[derive(Debug, thiserror::Error)]
pub enum HubError {
  /// A file could not be read or written.
  #[error("cannot read or write {}", path.display())]
  Io {
    /// The path involved.
    path: PathBuf,
    /// The underlying error.
    source: std::io::Error,
  },

  /// The registry is not valid TOML, or a field has the wrong type.
  #[error("{} is not a valid model registry", path.display())]
  Toml {
    /// The registry file.
    path: PathBuf,
    /// What the parser said.
    source: toml::de::Error,
  },

  /// An entry could not be written back as TOML.
  #[error("cannot write the entry as TOML")]
  Render(#[from] toml::ser::Error),

  /// The registry's `schema` is not the one this build reads.
  #[error("the registry has schema {found}, but this build reads only schema {supported}")]
  Schema {
    /// The schema in the file.
    found: u32,
    /// The schema this build reads.
    supported: u32,
  },

  /// An entry names no licence.
  #[error("model {name:?} names no licence; give its entry a `license`, since an entry without one is refused")]
  NoLicence {
    /// The entry.
    name: String,
  },

  /// An entry's revision is not a full commit.
  #[error(
    "model {name:?} has revision {revision:?}, which is not a 40-character lowercase hex commit; name a commit, \
     since a branch moves"
  )]
  BadRevision {
    /// The entry.
    name: String,
    /// What the registry says.
    revision: String,
  },

  /// An entry is inconsistent in itself.
  #[error("model {name:?} is not a valid entry: {reason}")]
  Invalid {
    /// The entry.
    name: String,
    /// What is wrong.
    reason: String,
  },

  /// No entry has this name.
  #[error("unknown model {name:?}; choose one of {known}")]
  Unknown {
    /// What was asked for.
    name: String,
    /// The names that exist, comma separated.
    known: String,
  },

  /// An entry has no file of this path.
  #[error("model {name:?} has no file {path:?}")]
  NoSuchFile {
    /// The entry.
    name: String,
    /// The path asked for.
    path: String,
  },

  /// A file has no checksum in the registry yet, so it has no key.
  #[error("file {path:?} of model {name:?} has no SHA-256 yet; run `the models pin {name}` first")]
  Unpinned {
    /// The entry.
    name: String,
    /// The file.
    path: String,
  },

  /// The model's files are not all in the store.
  #[error("model {name:?} is missing {files} file(s) ({bytes} bytes); run `the models fetch {name}` first")]
  NotFetched {
    /// The entry.
    name: String,
    /// How many files are missing.
    files: usize,
    /// Their size together.
    bytes: u64,
  },

  /// The licence class of a model needs the owner's acceptance.
  #[error("model {name:?} is licensed {license:?} ({class}); pass `--accept-license {name}` to use it")]
  LicenceNotAccepted {
    /// The entry.
    name: String,
    /// Its SPDX identifier.
    license: String,
    /// Its class, as the registry writes it.
    class: &'static str,
  },

  /// A file is not the size the registry says.
  #[error("{} is {actual} bytes, but the registry says {expected}", path.display())]
  Size {
    /// The file.
    path: PathBuf,
    /// The registry's size.
    expected: u64,
    /// The size on disk.
    actual: u64,
  },

  /// A file does not hash to what the registry says.
  #[error("{} has SHA-256 {actual}, but the registry says {expected}", path.display())]
  Checksum {
    /// The file.
    path: PathBuf,
    /// The registry's checksum.
    expected: String,
    /// The checksum of the bytes.
    actual: String,
  },

  /// A path to import or store is not a regular file.
  #[error("cannot use {}: {reason}", path.display())]
  NotRegular {
    /// The path.
    path: PathBuf,
    /// Why it is refused.
    reason: &'static str,
  },

  /// The Hub's answer is not what its API documents.
  #[error("the Hub's answer for {what} is not what its API documents: {reason}")]
  Answer {
    /// What was asked.
    what: String,
    /// What is wrong with the reply.
    reason: String,
  },

  /// A safetensors file's tensors are not the ones the model needs.
  #[error("the tensors in {path} do not match what the model needs: {reason}")]
  Shapes {
    /// The file in the repository.
    path: String,
    /// What the check found.
    reason: String,
  },

  /// A container could not be read.
  #[error(transparent)]
  Formats(#[from] the_formats::FormatsError),

  /// The download engine failed.
  #[error(transparent)]
  Ingest(IngestError),

  /// The store failed.
  #[error(transparent)]
  Store(StoreError),

  /// The work was cancelled; finished files are kept and a rerun resumes after them.
  #[error("cancelled")]
  Cancelled,
}

impl HubError {
  /// An I/O failure at `path`.
  pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
    Self::Io {
      path: path.into(),
      source,
    }
  }

  /// An entry that is inconsistent in itself.
  pub(crate) fn invalid(name: &str, reason: impl Into<String>) -> Self {
    Self::Invalid {
      name: name.to_owned(),
      reason: reason.into(),
    }
  }

  /// Whether this is a cancellation, however the layer below reported it.
  #[must_use]
  pub const fn is_cancelled(&self) -> bool {
    matches!(self, Self::Cancelled)
  }
}

impl From<IngestError> for HubError {
  fn from(error: IngestError) -> Self {
    if error.is_cancelled() {
      Self::Cancelled
    } else {
      Self::Ingest(error)
    }
  }
}

impl From<StoreError> for HubError {
  fn from(error: StoreError) -> Self {
    if matches!(error, StoreError::Cancelled) {
      Self::Cancelled
    } else {
      Self::Store(error)
    }
  }
}

/// What a panicked task of an async call is told as.
///
/// # Examples
///
/// Shown in use by [`fetch_async`](crate::fetch_async) and [`obtain_async`](crate::obtain_async), whose
/// [`HubError`] names it when their task panics.
#[cfg(feature = "net")]
pub(crate) const TASK_PANICKED: &str = "a Hub task panicked";

/// A refusal or failure of the async runtime as this crate's error, with `path` naming the work in an I/O error.
///
/// It goes through the engine's own mapping: a cancel and a closed task are [`HubError::Cancelled`], everything else
/// is [`HubError::Ingest`] (a call refused on a runtime or rayon thread is [`IngestError::WrongThread`]).
#[cfg(feature = "net")]
pub(crate) fn from_io(error: the_io::IoError, path: &std::path::Path) -> HubError {
  the_ingest::from_io(error, path).into()
}

// `the_io::ordered` asks for this conversion and gives no path, so a panic or a runtime that cannot start names none.
#[cfg(feature = "net")]
impl From<the_io::IoError> for HubError {
  fn from(error: the_io::IoError) -> Self {
    from_io(error, std::path::Path::new(""))
  }
}

#[cfg(all(test, feature = "net"))]
mod tests {
  use the_ingest::IngestError;
  use the_io::IoError;

  use super::{HubError, from_io};

  #[test]
  fn io_errors_map_through_the_ingest_mapping() {
    assert!(matches!(from_io(IoError::Cancelled, "x".as_ref()), HubError::Cancelled));
    assert!(matches!(HubError::from(IoError::Closed), HubError::Cancelled));

    let refused = HubError::from(IoError::SyncOnWorker {
      use_instead: "the_hub::fetch_async",
    });

    assert!(
      matches!(
        refused,
        HubError::Ingest(IngestError::WrongThread {
          use_instead: "the_hub::fetch_async"
        })
      ),
      "{refused}"
    );

    let inside = from_io(IoError::SyncInsideRuntime { use_instead: "x" }, "x".as_ref());

    assert!(matches!(inside, HubError::Ingest(IngestError::WrongThread { .. })));

    let panicked = from_io(
      IoError::Panicked {
        what: "boom".to_owned(),
      },
      "models/a".as_ref(),
    );

    assert!(matches!(&panicked, HubError::Ingest(IngestError::Io { path, .. }) if path.ends_with("models/a")));
  }
}
