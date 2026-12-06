//! Read-only memory maps of artifact files: the crate's only `unsafe` code.
//!
//! Safety contract: a mapping is sound only while no process truncates or rewrites the mapped file. Artifact files
//! satisfy this by construction: they are written in staging, hashed, renamed into place and never opened for writing
//! again; corruption is handled by moving the whole directory to quarantine (a rename, which leaves mapped pages valid)
//! and garbage collection removes artifacts by unlinking, which also leaves existing mappings valid. Only files inside
//! the store, or files a producer has just finished writing in its own staging, may be mapped here; never source data
//! that another program may change.

use std::fs::File;
use std::ops::Deref;
use std::path::Path;

use crate::error::{StoreError, io};

/// A read-only memory map of a whole artifact file, read as `&[u8]` through [`Deref`].
///
/// Made by [`Artifact::map`](crate::Artifact::map), which maps only files the store holds, and, through
/// [`Npy::open`](crate::Npy::open), by any caller that maps a file nothing rewrites or truncates while it is mapped
/// (this module's contract). The bytes stay valid for as long as the value lives, also after the artifact is
/// quarantined or collected.
///
/// # Examples
///
/// ```
/// use the_store::{Determinism, Producer, Recipe, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let recipe = Recipe::new("demo.weights", Producer::built_in("doc-example", "1"));
/// let (artifact, _) =
///   store.get_or_create(&recipe, Determinism::Exact, |dir| Ok(std::fs::write(dir.join("w.bin"), [1_u8, 2, 3])?))?;
///
/// let mapped = artifact.map("w.bin")?;
/// assert_eq!(&*mapped, [1, 2, 3]);
/// assert_eq!(mapped.len(), 3, "a slice's methods work through `Deref`");
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Mapped(
  /// The mapping; unmapped when this is dropped.
  memmap2::Mmap,
);

impl Deref for Mapped {
  type Target = [u8];

  fn deref(&self) -> &[u8] {
    &self.0
  }
}

impl AsRef<[u8]> for Mapped {
  fn as_ref(&self) -> &[u8] {
    &self.0
  }
}

impl Mapped {
  /// Maps `path`, which must be an immutable artifact file (see the module's safety contract).
  ///
  /// That is a file in the store, or one a producer has finished writing in its own staging.
  ///
  /// # Errors
  ///
  /// [`StoreError::Io`] if the file cannot be opened or mapped.
  pub(crate) fn open(path: &Path) -> Result<Self, StoreError> {
    let file = File::open(path).map_err(io(path))?;
    // SAFETY: the file is an artifact file, immutable once written (module contract), so the mapped bytes cannot
    // change or vanish while the map lives; the map is read-only.
    let map = unsafe { memmap2::Mmap::map(&file) }.map_err(io(path))?;

    Ok(Self(map))
  }

  /// The mapped bytes: the whole file, valid for as long as this value lives.
  pub(crate) fn bytes(&self) -> &[u8] {
    &self.0
  }
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn a_map_shows_the_whole_file_and_a_missing_one_is_an_io_error() -> TestResult {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("mapped.bin");
    std::fs::write(&path, b"mapped bytes")?;

    assert_eq!(Mapped::open(&path)?.bytes(), b"mapped bytes");

    std::fs::write(&path, b"")?;

    assert!(
      Mapped::open(&path)?.bytes().is_empty(),
      "an empty file maps to no bytes"
    );

    assert!(matches!(
      Mapped::open(&dir.path().join("absent")),
      Err(StoreError::Io { .. })
    ));

    Ok(())
  }
}
