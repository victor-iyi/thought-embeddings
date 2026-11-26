//! The size and SHA-256 of a file on disk, as a registry line.

use std::path::Path;

use the_ingest::IngestError;
#[cfg(feature = "net")]
pub(crate) use the_ingest::fetch::sha256_hex;
use the_store::{Cancel, Sha256};

use super::SourceFile;
use crate::HubError;

// The ingest engine owns the one SHA-256 reader; the hub keeps its own error for a file it cannot read.
/// The size and lowercase hexadecimal SHA-256 of the file at `path`, read once in blocks, `cancel` checked before
/// each.
///
/// # Errors
///
/// [`HubError::Io`] if it cannot be read, and [`HubError::Cancelled`] once `cancel` fires.
pub(crate) fn sha256_file(path: &Path, cancel: &Cancel) -> Result<(u64, String), HubError> {
  let measured = the_ingest::fetch::sha256_file(path, cancel).map_err(|error| match error {
    IngestError::Io { path, source } => HubError::io(path, source),
    other => other.into(),
  })?;

  #[cfg(feature = "testing")]
  crate::testing::count_source_bytes(measured.0);

  Ok(measured)
}

impl SourceFile {
  /// A file on disk as a registry line: its size and SHA-256, streamed with the hasher `add` checks with.
  ///
  /// `path` is the file's place under `dir` and, as written, its place in the repository and the artifact. `cancel`
  /// is checked before each block read; a caller with nothing to cancel passes `&Cancel::new()`.
  ///
  /// # Errors
  ///
  /// [`HubError::NotRegular`] if `path` is not a plain relative path or names anything but a regular file,
  /// [`HubError::Io`] if it cannot be read, and [`HubError::Cancelled`] once `cancel` fires.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_hub::source::SourceFile;
  ///
  /// let dir = tempfile::tempdir()?;
  /// std::fs::write(dir.path().join("note.txt"), "abc")?;
  ///
  /// let line = SourceFile::measure(dir.path(), "note.txt", &the_store::Cancel::new())?;
  ///
  /// assert_eq!(line.bytes, 3);
  /// assert_eq!(line.sha256_text(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn measure(dir: &Path, path: &str, cancel: &Cancel) -> Result<Self, HubError> {
    let full = regular_file(dir, path)?;
    let (bytes, sha256) = sha256_file(&full, cancel)?;
    let sha256 = Sha256::parse_lower(&sha256)
      .ok_or_else(|| HubError::invalid(path, format!("the hasher wrote {sha256:?}, not a SHA-256")))?;

    Ok(Self {
      path: path.to_owned(),
      bytes,
      sha256: Some(sha256),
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

#[cfg(test)]
mod tests {
  use the_store::Cancel;

  use super::SourceFile;
  use crate::HubError;

  #[test]
  fn a_cancelled_measure_returns_cancelled() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    std::fs::write(dir.path().join("note.txt"), "abc")?;

    let cancel = Cancel::new();
    cancel.cancel();

    assert!(matches!(
      SourceFile::measure(dir.path(), "note.txt", &cancel),
      Err(HubError::Cancelled)
    ));

    Ok(())
  }
}
