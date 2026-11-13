//! An artifact's small JSON files (names, folds, skipped folds): written pretty, read back whole.

use std::path::Path;

use serde::{Deserialize, Serialize};
use the_ir::IrError;

use crate::error::ViewError;

/// Writes `value` as pretty JSON to `dir/name`.
///
/// # Errors
///
/// [`ViewError::Ir`] if it cannot be serialised or written.
pub(crate) fn write_json<T: Serialize>(dir: &Path, name: &str, value: &T) -> Result<(), ViewError> {
  let path = dir.join(name);

  let json = serde_json::to_vec_pretty(value).map_err(|source| IrError::Json {
    path: path.clone(),
    source,
  })?;

  std::fs::write(&path, json).map_err(|source| IrError::io(&path, source))?;

  Ok(())
}

/// Reads `dir/name` as JSON.
///
/// # Errors
///
/// [`ViewError::Ir`] if it cannot be read or parsed.
pub(crate) fn read_json<T: for<'de> Deserialize<'de>>(dir: &Path, name: &str) -> Result<T, ViewError> {
  let path = dir.join(name);
  let text = std::fs::read(&path).map_err(|source| IrError::io(&path, source))?;

  Ok(serde_json::from_slice(&text).map_err(|source| IrError::Json { path, source })?)
}
