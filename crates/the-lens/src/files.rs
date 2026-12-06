//! The JSON files of the lens artifacts, written hashed and read back, in one place.

use std::path::Path;

use serde::Serialize;
use serde::de::DeserializeOwned;
use the_store::{Artifact, FileEntry, write_file};

use crate::LensError;

/// Writes `value` as pretty JSON to `dir/name` and returns the file's entry.
///
/// # Errors
///
/// [`LensError::Json`] when the value does not serialise, and the store's error when the file cannot be written.
pub(crate) fn write_json<T: Serialize>(dir: &Path, name: &str, value: &T) -> Result<FileEntry, LensError> {
  let bytes = serde_json::to_vec_pretty(value).map_err(|source| LensError::Json {
    path: dir.join(name),
    source,
  })?;

  Ok(write_file(dir, name, &bytes)?)
}

/// Reads the JSON file `name` of `artifact`.
///
/// # Errors
///
/// [`LensError::Io`] or [`LensError::Json`] when the file does not read, and the store's error for a path that is
/// not the artifact's.
pub(crate) fn read_json<T: DeserializeOwned>(artifact: &Artifact, name: &str) -> Result<T, LensError> {
  let path = artifact.path(name)?;
  let bytes = std::fs::read(&path).map_err(|source| LensError::Io {
    path: path.clone(),
    source,
  })?;

  serde_json::from_slice(&bytes).map_err(|source| LensError::Json { path, source })
}
