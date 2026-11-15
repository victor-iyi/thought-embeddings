//! Listings of the regular files under an artifact directory: a published one, or a producer's staging.

use std::fs;
use std::path::{Path, PathBuf};

use super::MANIFEST;
use super::paths::is_os_metadata;
use crate::error::{StoreError, io};

/// Lists every regular file under `dir` except the manifest and OS metadata, as sorted `/`-separated relative paths.
///
/// `dir` is a published (or fetched) artifact directory. Symbolic links and other special entries are neither
/// listed nor followed.
///
/// # Errors
///
/// [`StoreError::Io`] if a directory cannot be listed or an entry's type cannot be read.
pub(crate) fn list_files(dir: &Path) -> Result<Vec<String>, StoreError> {
  walk_files(dir, Walk::Published)
}

// Staging is listed whole: a producer's file under an OS metadata name is refused by `safe_path`, and anything that is
// not a regular file or directory is refused here, never dropped.
/// Lists every regular file under `dir` except the manifest, OS metadata included, as sorted relative paths.
///
/// `dir` is a staging directory a producer has finished writing.
///
/// # Errors
///
/// [`StoreError::SpecialFile`] for an entry that is neither a regular file nor a directory (a symbolic link, say),
/// and [`StoreError::Io`] as for [`list_files`].
pub(crate) fn list_staging_files(dir: &Path) -> Result<Vec<String>, StoreError> {
  walk_files(dir, Walk::Staging)
}

/// What a walk lists, and what it does with entries it does not list.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Walk {
  /// A published or fetched artifact: OS metadata names and special entries are skipped (and not followed).
  Published,
  /// A producer's staging: everything is listed, and a special entry is refused with [`StoreError::SpecialFile`].
  Staging,
}

/// Walks `dir` for regular files other than the manifest, treating OS metadata and special entries as `walk` says.
///
/// The paths returned are relative to `dir`, `/`-separated and sorted. Symbolic links are never followed.
///
/// # Errors
///
/// [`StoreError::Io`] if a directory cannot be listed or an entry's type cannot be read, and
/// [`StoreError::SpecialFile`] for a special entry in staging.
fn walk_files(dir: &Path, walk: Walk) -> Result<Vec<String>, StoreError> {
  let relative = |path: &Path| {
    path
      .strip_prefix(dir)
      .unwrap_or(path)
      .components()
      .map(|part| part.as_os_str().to_string_lossy())
      .collect::<Vec<_>>()
      .join("/")
  };

  let mut out = Vec::new();
  let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];

  while let Some(current) = stack.pop() {
    for entry in fs::read_dir(&current).map_err(io(&current))? {
      let entry = entry.map_err(io(&current))?;
      let path = entry.path();
      let kind = entry.file_type().map_err(io(&path))?;

      if walk == Walk::Published && is_os_metadata(&entry.file_name().to_string_lossy()) {
        tracing::debug!(path = %path.display(), "ignoring a file the OS file browser wrote");
        continue;
      }

      if kind.is_dir() {
        stack.push(path);
      } else if kind.is_file() {
        let text = relative(&path);

        if text != MANIFEST {
          out.push(text);
        }
      } else if walk == Walk::Staging {
        return Err(StoreError::SpecialFile(relative(&path)));
      }
    }
  }

  out.sort();

  Ok(out)
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn listings_skip_the_manifest_and_os_metadata_only_where_asked() -> TestResult {
    let dir = tempfile::tempdir()?;
    fs::create_dir_all(dir.path().join("deep/er"))?;
    fs::create_dir_all(dir.path().join("._hidden"))?;

    for file in [
      "z.bin",
      "deep/er/a.bin",
      "deep/.DS_Store",
      MANIFEST,
      "._hidden/inner.bin",
      "deep/manifest.json",
    ] {
      fs::write(dir.path().join(file), b"x")?;
    }

    assert_eq!(
      list_files(dir.path())?,
      ["deep/er/a.bin", "deep/manifest.json", "z.bin"]
    );

    assert_eq!(
      list_staging_files(dir.path())?,
      [
        "._hidden/inner.bin",
        "deep/.DS_Store",
        "deep/er/a.bin",
        "deep/manifest.json",
        "z.bin"
      ]
    );

    assert!(matches!(
      list_files(&dir.path().join("absent")),
      Err(StoreError::Io { .. })
    ));

    Ok(())
  }

  #[cfg(unix)]
  #[test]
  fn listings_do_not_follow_or_list_symbolic_links() -> TestResult {
    let dir = tempfile::tempdir()?;
    let outside = tempfile::tempdir()?;
    fs::write(outside.path().join("secret.bin"), b"s")?;
    fs::write(dir.path().join("real.bin"), b"r")?;
    std::os::unix::fs::symlink(outside.path(), dir.path().join("linked-dir"))?;
    std::os::unix::fs::symlink(outside.path().join("secret.bin"), dir.path().join("linked.bin"))?;

    assert_eq!(list_files(dir.path())?, ["real.bin"]);

    // In staging the same links are refused by name, not skipped.
    assert!(matches!(
      list_staging_files(dir.path()),
      Err(StoreError::SpecialFile(path)) if path == "linked-dir" || path == "linked.bin"
    ));

    Ok(())
  }
}
