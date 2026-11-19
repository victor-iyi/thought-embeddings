//! The size and SHA-256 of a file on disk, as a registry line.

use std::path::Path;

use the_ingest::IngestError;
pub(crate) use the_ingest::fetch::sha256_hex;
use the_store::Cancel;

use super::SourceFile;
use crate::HubError;

// The ingest engine owns the one SHA-256 reader; the hub keeps its own error for a file it cannot read.
/// The size and lowercase hexadecimal SHA-256 of the file at `path`, read once in blocks.
///
/// # Errors
///
/// [`HubError::Io`] if it cannot be read.
pub(crate) fn sha256_file(path: &Path) -> Result<(u64, String), HubError> {
  the_ingest::fetch::sha256_file(path, &Cancel::new()).map_err(|error| match error {
    IngestError::Io { path, source } => HubError::io(path, source),
    other => other.into(),
  })
}

impl SourceFile {
  /// A file on disk as a registry line: its size and SHA-256, streamed with the hasher `add` checks with.
  ///
  /// `path` is the file's place under `dir` and, as written, its place in the repository and the artifact.
  ///
  /// # Errors
  ///
  /// [`HubError::NotRegular`] if `path` is not a plain relative path or names anything but a regular file, and
  /// [`HubError::Io`] if it cannot be read.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_hub::source::SourceFile;
  ///
  /// let dir = tempfile::tempdir()?;
  /// std::fs::write(dir.path().join("note.txt"), "abc")?;
  ///
  /// let line = SourceFile::measure(dir.path(), "note.txt")?;
  ///
  /// assert_eq!(line.bytes, 3);
  /// assert_eq!(line.sha256, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn measure(dir: &Path, path: &str) -> Result<Self, HubError> {
    let full = regular_file(dir, path)?;
    let (bytes, sha256) = sha256_file(&full)?;

    Ok(Self {
      path: path.to_owned(),
      bytes,
      sha256,
    })
  }
}

/// `dir` joined with `path`, if `path` is a plain relative path and names a regular file (not a link).
pub(crate) fn regular_file(dir: &Path, path: &str) -> Result<std::path::PathBuf, HubError> {
  let plain = !path.is_empty()
    && !path.starts_with('/')
    && !path.contains('\\')
    && path
      .split('/')
      .all(|part| !part.is_empty() && part != "." && part != "..");

  let full = dir.join(path);

  if !plain {
    return Err(HubError::NotRegular {
      path: full,
      reason: "a file's path is relative, with no `.`, `..` or empty part",
    });
  }

  let meta = std::fs::symlink_metadata(&full).map_err(|source| HubError::io(&full, source))?;

  if !meta.is_file() {
    return Err(HubError::NotRegular {
      path: full,
      reason: "only regular files are taken, never links or folders",
    });
  }

  Ok(full)
}
