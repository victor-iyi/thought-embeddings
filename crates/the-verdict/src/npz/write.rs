//! [`NpzWriter`]: named arrays into a stored `.npz` that numpy and [`Npz`](super::Npz) read, written whole or not at
//! all.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use the_store::{NpyDtype, npy_bytes};

use super::{npy, npz_error, zip};
use crate::{NpzError, VerdictError};

/// Named arrays gathered in memory, then written as one stored (uncompressed) `.npz`, as `np.savez` writes it.
///
/// Members keep the order they were added in; a name added twice keeps its first place and takes the new array.
/// Numbers are written by [`the_store::npy_bytes`], strings as `<U{n}`. A zero-dimensional array is not written.
///
/// # Examples
///
/// ```
/// use the_verdict::{Npz, NpzWriter};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("arrays.npz");
///
/// let mut writer = NpzWriter::new();
/// writer.array("embeddings", &[2, 3], &[0.0_f32, 1.0, 2.0, 3.0, 4.0, 5.0])?;
/// writer.strings("subject", &["A".to_owned(), "B".to_owned()])?;
/// writer.write(&path)?;
///
/// let npz = Npz::open(&path)?;
/// assert_eq!(npz.names(), ["embeddings", "subject"]);
/// assert_eq!(npz.array("embeddings")?.shape, [2, 3]);
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, Default)]
pub struct NpzWriter {
  /// Each member's file name (`<name>.npy`) and `.npy` bytes, in order.
  members: Vec<(String, Vec<u8>)>,
}

impl NpzWriter {
  /// An archive with no arrays yet.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Adds array `name` of `shape` (C order); `shape` must hold exactly `data.len()` values.
  ///
  /// # Errors
  ///
  /// [`NpzError::Npy`] when `shape` is empty, does not hold `data.len()` values or has too many dimensions.
  pub fn array<T: NpyDtype>(&mut self, name: &str, shape: &[u64], data: &[T]) -> Result<&mut Self, NpzError> {
    let bytes = npy_bytes(shape, data).map_err(|error| NpzError::Npy {
      member: name.to_owned(),
      reason: error.to_string(),
    })?;

    Ok(self.put(name, bytes))
  }

  /// Adds the one-dimensional string array `name`, as fixed-width unicode (`<U{n}`).
  ///
  /// # Errors
  ///
  /// [`NpzError::Npy`] when the header cannot describe the array.
  pub fn strings(&mut self, name: &str, values: &[String]) -> Result<&mut Self, NpzError> {
    let bytes = npy::unicode(name, values)?;

    Ok(self.put(name, bytes))
  }

  /// The array names, in archive order.
  #[must_use]
  pub fn names(&self) -> Vec<&str> {
    self
      .members
      .iter()
      .map(|(file, _)| file.strip_suffix(".npy").unwrap_or(file))
      .collect()
  }

  /// Puts `bytes` under `name`, replacing an array of the same name in its place.
  fn put(&mut self, name: &str, bytes: Vec<u8>) -> &mut Self {
    let file = format!("{name}.npy");

    match self.members.iter_mut().find(|(existing, _)| *existing == file) {
      Some((_, old)) => *old = bytes,
      None => self.members.push((file, bytes)),
    }

    self
  }

  /// The archive's bytes.
  ///
  /// # Errors
  ///
  /// [`NpzError::Zip`] when a member or the archive passes the plain zip format's 4 GiB or 65,534 members.
  pub fn to_bytes(&self) -> Result<Vec<u8>, NpzError> {
    zip::stored(&self.members)
  }

  /// Writes the archive to `path`: staged as `<path>.partial` beside it, synced, then renamed into place, so a
  /// reader sees the whole archive or none of it.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when the archive is too large for a plain zip ([`NpzError::Zip`]) or the file cannot be
  /// written or moved into place ([`NpzError::Io`]); a staged file left by a failure is removed.
  pub fn write(&self, path: impl AsRef<Path>) -> Result<(), VerdictError> {
    let path = path.as_ref();
    let bytes = self.to_bytes().map_err(|error| npz_error(path, error))?;
    let staged = staged_path(path);

    let written = std::fs::File::create(&staged)
      .and_then(|mut file| {
        file.write_all(&bytes)?;
        file.sync_all()
      })
      .and_then(|()| std::fs::rename(&staged, path));

    if let Err(error) = written {
      // Best effort: the staged file is ours, and a failed write must not leave half an archive behind.
      let _ = std::fs::remove_file(&staged);

      return Err(npz_error(path, NpzError::Io(error)));
    }

    Ok(())
  }
}

/// Where an archive is staged before it is renamed to `path`: `path` with `.partial` added to its file name.
fn staged_path(path: &Path) -> PathBuf {
  let mut name = path.file_name().map_or_default(ToOwned::to_owned);
  name.push(".partial");

  path.with_file_name(name)
}
