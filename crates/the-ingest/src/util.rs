//! Two helpers the engine's modules share: an engine error as a store producer's error, and a JSON file read into a
//! type.

use std::fs;
use std::path::Path;

use the_adapter::IngestError;
use the_store::{BoxError, StoreError};

// The store reports a producer's cancellation only when it is its own error type.
/// An engine error as a store producer's error, a cancellation as [`StoreError::Cancelled`].
pub(crate) fn box_error(error: IngestError) -> BoxError {
  if error.is_cancelled() {
    Box::new(StoreError::Cancelled)
  } else {
    Box::new(error)
  }
}

/// Reads a JSON file into `T`.
///
/// # Errors
///
/// [`IngestError::Io`] if the file cannot be read, [`IngestError::Json`] if it does not parse as `T`; both name it.
pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, IngestError> {
  let text = fs::read(path).map_err(|source| IngestError::io(path, source))?;

  serde_json::from_slice(&text).map_err(|source| IngestError::Json {
    path: path.to_path_buf(),
    source,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_cancelled_engine_error_becomes_the_stores_own_cancellation() {
    let cancelled = box_error(IngestError::Cancelled);

    assert!(matches!(
      cancelled.downcast_ref::<StoreError>(),
      Some(StoreError::Cancelled)
    ));

    let other = box_error(IngestError::NotBuilt("x".to_owned()));

    assert!(matches!(
      other.downcast_ref::<IngestError>(),
      Some(IngestError::NotBuilt(_))
    ));
  }

  #[test]
  fn read_json_names_the_file_on_a_missing_file_and_on_bad_json() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let missing = dir.path().join("missing.json");

    assert!(matches!(read_json::<u32>(&missing), Err(IngestError::Io { path, .. }) if path == missing));

    let bad = dir.path().join("bad.json");
    fs::write(&bad, b"{not json")?;

    assert!(matches!(read_json::<u32>(&bad), Err(IngestError::Json { path, .. }) if path == bad));

    fs::write(&bad, b"[1, 2]")?;
    assert_eq!(read_json::<Vec<u32>>(&bad)?, [1, 2]);

    Ok(())
  }
}
