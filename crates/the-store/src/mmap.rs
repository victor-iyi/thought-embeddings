//! Read-only memory maps of artifact files: the crate's only `unsafe` code.
//!
//! Safety contract: a mapping is sound only while no process truncates or rewrites the mapped file. Artifact files
//! satisfy this by construction: they are written in staging, hashed, renamed into place and never opened for writing
//! again; corruption is handled by moving the whole directory to quarantine (a rename, which leaves mapped pages valid)
//! and garbage collection removes artifacts by unlinking, which also leaves existing mappings valid. Only files inside
//! the store, or files a producer has just finished writing in its own staging, may be mapped here; never source data
//! that another program may change.

use std::fs::File;
use std::path::Path;

use crate::error::{StoreError, io};

/// A read-only memory map of a whole file.
#[derive(Debug)]
pub(crate) struct Mapped(
  /// The mapping; unmapped when this is dropped.
  memmap2::Mmap,
);

impl Mapped {
  /// Maps `path`, which must be an immutable artifact file (see the module's safety contract).
  ///
  /// # Arguments
  ///
  /// * `path` - a file in the store, or one a producer has finished writing in its own staging.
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

  #[test]
  fn a_map_shows_the_whole_file_and_a_missing_one_is_an_io_error() -> Result<(), Box<dyn std::error::Error>> {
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
