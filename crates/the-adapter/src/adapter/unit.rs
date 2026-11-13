//! A dataset's units, and where its source is downloaded from.

use std::path::Path;

use crate::error::IngestError;

/// One unit of a dataset's source: the files one recording is lowered from (one session of one subject, typically).
///
/// The engine parses and lowers units independently and in parallel, largest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unit {
  /// Its name, unique within the dataset and stable across machines (a file name, say).
  ///
  /// It identifies the recording, so two units with equal bytes are still two recordings.
  pub name: String,
  /// The subject, as the dataset codes it (`ZAB`, `sub-01`).
  pub subject: String,
  /// The session, if the dataset has more than one per subject.
  pub session: Option<String>,
  /// The task, if the dataset has more than one.
  pub task: Option<String>,
  /// Its source files, relative to the source folder, in the order the adapter reads them.
  ///
  /// The engine opens them as [`Source`](crate::Source)s in this order.
  pub files: Vec<String>,
  /// Their total size in bytes: the engine starts the largest units first, so the longest one does not run last.
  pub bytes: u64,
}

impl Unit {
  /// A unit of the files `files` under `root`, sized by asking the filesystem, with no session and no task.
  ///
  /// The size is the sum of the files' sizes, so [`Unit::bytes`] cannot disagree with [`Unit::files`].
  ///
  /// # Arguments
  ///
  /// * `name` - The unit's name, unique within the dataset.
  /// * `subject` - The subject, as the dataset codes it.
  /// * `files` - The unit's files, relative to `root`, in the order the adapter reads them.
  ///
  /// # Errors
  ///
  /// [`IngestError::Io`] naming the first file whose size cannot be read (a missing file, say).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::Unit;
  ///
  /// let dir = tempfile::tempdir()?;
  /// std::fs::write(dir.path().join("s1.dat"), b"12345")?;
  /// std::fs::write(dir.path().join("s1.txt"), b"678")?;
  ///
  /// let files = vec!["s1.dat".to_owned(), "s1.txt".to_owned()];
  /// let unit = Unit::from_files(dir.path(), "s1", "S1", files)?.task("reading");
  ///
  /// assert_eq!(unit.bytes, 8);
  /// assert_eq!((unit.session.as_deref(), unit.task.as_deref()), (None, Some("reading")));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn from_files(
    root: &Path,
    name: impl Into<String>,
    subject: impl Into<String>,
    files: Vec<String>,
  ) -> Result<Self, IngestError> {
    let mut bytes = 0;

    // One `stat` per file of one unit: nothing here is worth another thread.
    for file in &files {
      let path = root.join(file);

      bytes += std::fs::metadata(&path)
        .map_err(|source| IngestError::io(&path, source))?
        .len();
    }

    Ok(Self {
      name: name.into(),
      subject: subject.into(),
      session: None,
      task: None,
      files,
      bytes,
    })
  }

  /// The unit with its session set to `session`.
  #[must_use]
  pub fn session(mut self, session: impl Into<String>) -> Self {
    self.session = Some(session.into());

    self
  }

  /// The unit with its task set to `task`.
  #[must_use]
  pub fn task(mut self, task: impl Into<String>) -> Self {
    self.task = Some(task.into());

    self
  }
}

/// Where a dataset's source can be downloaded from.
///
/// # Examples
///
/// A dataset published as two files at fixed addresses, one of them with a size and a checksum to verify:
///
/// ```
/// use the_adapter::{Remote, RemoteFile};
///
/// let remote = Remote::Files(vec![
///   RemoteFile {
///     path: "sub-01/eeg.edf".to_owned(),
///     url: "https://example.org/data/sub-01/eeg.edf".to_owned(),
///     bytes: Some(1_048_576),
///     sha256: Some("9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08".to_owned()),
///   },
///   RemoteFile {
///     path: "README.txt".to_owned(),
///     url: "https://example.org/data/README.txt".to_owned(),
///     bytes: None,
///     sha256: None,
///   },
/// ]);
///
/// let Remote::Files(files) = &remote else { unreachable!("built as a list of files") };
/// assert_eq!(files.iter().filter(|file| file.sha256.is_some()).count(), 1);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Remote {
  /// An OSF project's storage: every file the adapter's [`Adapter::place`](super::Adapter::place) maps to a local path.
  Osf {
    /// The project's id (`q3zws` for `https://osf.io/q3zws/`).
    project: &'static str,
  },
  /// Files at fixed URLs, downloaded as listed.
  Files(Vec<RemoteFile>),
}

/// One file to download, for [`Remote::Files`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteFile {
  /// Where it goes, relative to the source folder.
  pub path: String,
  /// Where it comes from (an `https` URL).
  pub url: String,
  /// Its size in bytes, if published: shown as progress and checked against what arrives.
  pub bytes: Option<u64>,
  /// Its SHA-256 in lowercase hex, if published.
  ///
  /// A download that does not match it is refused with [`IngestError::Checksum`].
  pub sha256: Option<String>,
}
