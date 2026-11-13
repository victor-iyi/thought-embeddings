//! `StoreStatus`, what `Store.status()` reports: counts of the store's contents.

use std::path::PathBuf;

use pyo3::prelude::*;

/// Counts reported by `Store.status`.
///
/// Example:
///     >>> status = store.status()
///     >>> status.artifacts, status.pins
///     (0, 0)
#[pyclass(module = "thought_embeddings.store", frozen, get_all)]
pub(crate) struct StoreStatus {
  /// The store's root directory.
  root: PathBuf,
  /// Published artifacts whose manifest reads.
  artifacts: usize,
  /// Published artifacts whose manifest does not parse; verifying them quarantines them.
  unreadable: usize,
  /// Bytes the artifacts occupy.
  bytes: u64,
  /// Named pins.
  pins: usize,
  /// Staging directories left behind by interrupted producers.
  stale_staging: usize,
  /// Artifacts moved aside after failing verification.
  quarantined: usize,
  /// The remote tier, if one is attached.
  remote: Option<String>,
}

impl From<the::store::StoreStatus> for StoreStatus {
  fn from(status: the::store::StoreStatus) -> Self {
    Self {
      root: status.root,
      artifacts: status.artifacts,
      unreadable: status.unreadable,
      bytes: status.bytes,
      pins: status.pins,
      stale_staging: status.stale_staging,
      quarantined: status.quarantined,
      remote: status.remote,
    }
  }
}

#[pymethods]
impl StoreStatus {
  /// The root, artifact count and size, as Python would spell them.
  ///
  /// Returns:
  ///     The text, with the root quoted as Python quotes a string.
  ///
  /// Example:
  ///     >>> Store('/tmp/store').status()
  ///     StoreStatus(root='/tmp/store', artifacts=0, bytes=0)
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    Ok(format!(
      "StoreStatus(root={}, artifacts={}, bytes={})",
      crate::convert::repr(py, self.root.to_string_lossy())?,
      self.artifacts,
      self.bytes
    ))
  }
}
