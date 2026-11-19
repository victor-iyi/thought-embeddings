//! `.npz` archives as `np.savez` and `np.savez_compressed` write them, the readings an extract file holds, and a
//! writer whose archives numpy and this reader both read.

mod npy;
mod readings;
mod write;
mod zip;

#[cfg(test)]
mod tests;

use std::path::{Path, PathBuf};

pub use npy::{NpyArray, NpyData};
pub use readings::{NpzReadings, TextVectors};
pub use write::NpzWriter;

use crate::{NpzError, VerdictError};

/// An `.npz` archive held in memory, its members read on demand.
///
/// Members may be stored or deflated; zip64 archives (which numpy writes only past 4 GiB) are refused.
#[derive(Clone, Debug)]
pub struct Npz {
  /// Where it was read from, for errors.
  path: PathBuf,
  /// The whole archive.
  bytes: Vec<u8>,
  /// Its central directory.
  members: Vec<zip::Member>,
}

impl Npz {
  /// Reads the archive at `path` and its central directory.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when the file cannot be read or is not a readable zip archive.
  pub fn open(path: impl AsRef<Path>) -> Result<Self, VerdictError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|error| npz_error(path, NpzError::Io(error)))?;

    Self::from_bytes(path, bytes)
  }

  /// Wraps archive bytes; `path` names them in errors.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when the bytes are not a readable zip archive.
  pub fn from_bytes(path: impl AsRef<Path>, bytes: Vec<u8>) -> Result<Self, VerdictError> {
    let path = path.as_ref();
    let members = zip::members(&bytes).map_err(|error| npz_error(path, error))?;

    Ok(Self {
      path: path.to_owned(),
      bytes,
      members,
    })
  }

  /// The array names, without their `.npy` suffix, in archive order.
  #[must_use]
  pub fn names(&self) -> Vec<&str> {
    self
      .members
      .iter()
      .map(|member| member.name.strip_suffix(".npy").unwrap_or(&member.name))
      .collect()
  }

  /// Whether the archive has an array `name`.
  #[must_use]
  pub fn contains(&self, name: &str) -> bool {
    self.member(name).is_some()
  }

  /// The member holding array `name`.
  fn member(&self, name: &str) -> Option<&zip::Member> {
    let file = format!("{name}.npy");

    self
      .members
      .iter()
      .find(|member| member.name == file || member.name == name)
  }

  /// Reads array `name`.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when there is no such array or it cannot be decoded.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// use the_verdict::Npz;
  ///
  /// let archive = Npz::open("embeddings.npz")?;
  /// let embeddings = archive.array("embeddings")?;
  ///
  /// println!("{:?}", embeddings.shape);
  /// # Ok::<(), the_verdict::VerdictError>(())
  /// ```
  pub fn array(&self, name: &str) -> Result<NpyArray, VerdictError> {
    let member = self
      .member(name)
      .ok_or_else(|| self.error(NpzError::Missing(name.to_owned())))?;
    let bytes = zip::extract(&self.bytes, member).map_err(|error| self.error(error))?;

    npy::parse(name, &bytes).map_err(|error| self.error(error))
  }

  /// Reads the numeric array `name` as f64 values and their shape, widened as it is decoded.
  ///
  /// A stored member is read from the archive in place, and no typed copy of the values is made, so a large matrix
  /// is held once besides the archive.
  ///
  /// # Errors
  ///
  /// [`VerdictError::Npz`] when there is no such array, it cannot be decoded or it is not numeric.
  pub fn floats(&self, name: &str) -> Result<(Vec<usize>, Vec<f64>), VerdictError> {
    let member = self
      .member(name)
      .ok_or_else(|| self.error(NpzError::Missing(name.to_owned())))?;
    let bytes = zip::extract(&self.bytes, member).map_err(|error| self.error(error))?;

    npy::parse_f64(name, &bytes).map_err(|error| self.error(error))
  }

  /// Wraps an archive error with this archive's path.
  fn error(&self, source: NpzError) -> VerdictError {
    npz_error(&self.path, source)
  }
}

/// Wraps an archive error with its path.
fn npz_error(path: &Path, source: NpzError) -> VerdictError {
  VerdictError::Npz {
    path: path.to_owned(),
    source,
  }
}
