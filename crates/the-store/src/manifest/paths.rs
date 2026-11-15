//! The rules a path inside an artifact obeys, and the names the operating system's file browser writes on its own.

use std::path::Path;

use super::MANIFEST;
use crate::error::StoreError;

/// Checks that `relative` may name a file inside an artifact, and returns it as a [`Path`] ready to join onto one.
///
/// The path must be non-empty, relative and made only of normal components: no `..`, no root, no drive prefix, no
/// backslash. It may not be the manifest's own name.
///
/// # Errors
///
/// [`StoreError::InvalidPath`] for an empty, absolute, climbing or backslashed path or the manifest's own name, and
/// [`StoreError::ReservedPath`] if any component is a name the OS file browser writes.
pub(crate) fn safe_path(relative: &str) -> Result<&Path, StoreError> {
  let path = Path::new(relative);

  let normal = path
    .components()
    .all(|part| matches!(part, std::path::Component::Normal(_)));

  if relative.is_empty() || !normal || relative == MANIFEST || relative.contains('\\') {
    return Err(StoreError::InvalidPath(relative.to_owned()));
  }

  // A published artifact's listing skips these names, so a file under one would never be hashed, verified or copied.
  if path
    .components()
    .any(|part| is_os_metadata(&part.as_os_str().to_string_lossy()))
  {
    return Err(StoreError::ReservedPath(relative.to_owned()));
  }

  Ok(path)
}

/// Checks `relative` with [`safe_path`] and writes it the way the manifest lists it: components joined by `/`.
///
/// Empty and `.` components disappear: `a//b` and `a/./b` both become `a/b`.
///
/// # Errors
///
/// As [`safe_path`].
pub(crate) fn normalize(relative: &str) -> Result<String, StoreError> {
  let path = safe_path(relative)?;

  let parts: Vec<_> = path
    .components()
    .map(|part| part.as_os_str().to_string_lossy())
    .collect();

  Ok(parts.join("/"))
}

// Finder and Explorer drop these into any folder a person opens; one inside an artifact is not corruption.
/// Whether `name` is a file the operating system's file browser writes on its own.
///
/// `name` is one path component (a file or directory name), not a whole path.
pub(crate) fn is_os_metadata(name: &str) -> bool {
  name == ".DS_Store" || name == "Thumbs.db" || name == "desktop.ini" || name.starts_with("._")
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn normalize_joins_components_with_slashes_and_drops_empty_ones() -> TestResult {
    assert_eq!(normalize("a//b/./c.npy")?, "a/b/c.npy");
    assert_eq!(normalize("plain.bin")?, "plain.bin");

    assert!(
      matches!(normalize("./a"), Err(StoreError::InvalidPath(_))),
      "a leading . is not a normal component"
    );

    assert!(matches!(normalize("a/Thumbs.db"), Err(StoreError::ReservedPath(_))));

    assert!(
      matches!(normalize("._resource/x"), Err(StoreError::ReservedPath(_))),
      "any component counts"
    );

    assert!(
      normalize("sub/manifest.json").is_ok(),
      "only the top-level manifest name is taken"
    );

    Ok(())
  }

  #[test]
  fn os_metadata_names_are_exactly_the_four_browsers_write() {
    for name in [".DS_Store", "Thumbs.db", "desktop.ini", "._x", "._"] {
      assert!(is_os_metadata(name), "{name}");
    }

    for name in ["DS_Store", ".DS_Store2", "thumbs.db", "Desktop.ini", "_.x", "a._b"] {
      assert!(!is_os_metadata(name), "{name}");
    }
  }
}
