//! `Artifact`, one verified artifact as Python reads it, and the lookup of many artifacts at once.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use pyo3::prelude::*;
use rayon::prelude::*;
use the::store::{Artifact, Cancel, Key, Store, StoreError};

use super::error::to_py;

/// The directory of each artifact in `keys`, verified, in the order given; `None` where the store has none.
///
/// Without a remote tier the lookups run on every core: each one reads and checks an artifact's manifest and stamps,
/// and re-hashes its files when the stamp is stale, so a dataset's recordings are found in the time of the slowest,
/// not of their sum. Once one lookup fails, lookups later in `keys` are skipped. With a remote tier
/// ([`Store::has_remote`]) a miss fetches the whole artifact, so the lookups run one at a time, as fetches always
/// have. Once `cancel` fires, lookups not yet started are skipped.
///
/// # Errors
///
/// The error of the first key, in the order given, whose lookup failed, so the report does not depend on which
/// thread got there first; [`StoreError::Cancelled`] for a lookup skipped after `cancel` fired.
pub(crate) fn artifact_dirs(store: &Store, keys: &[Key], cancel: &Cancel) -> Result<Vec<Option<PathBuf>>, StoreError> {
  let lookup = |key: &Key| -> Result<Option<PathBuf>, StoreError> {
    cancel.check()?;

    Ok(store.get(key)?.map(|artifact| artifact.dir))
  };

  // Concurrent fetches from a slow remote are a decision for the store, not for this lookup.
  if store.has_remote() {
    return keys.iter().map(lookup).collect();
  }

  // The lowest position whose lookup failed. A key after it is skipped: whatever it finds, the report is that
  // earlier failure. A key before it always runs, so the first failure in key order is always found.
  let failed = AtomicUsize::new(usize::MAX);

  // Collected by position, so the answers line up with `keys` whichever lookup finishes first.
  let found: Vec<Result<Option<PathBuf>, StoreError>> = keys
    .par_iter()
    .enumerate()
    .map(|(at, key)| {
      // Reported as cancelled, never seen: an earlier key holds the error that is returned.
      if at > failed.load(Ordering::Relaxed) {
        return Err(StoreError::Cancelled);
      }

      let result = lookup(key);

      if result.is_err() {
        failed.fetch_min(at, Ordering::Relaxed);
      }

      result
    })
    .collect();

  found.into_iter().collect()
}

/// One published artifact, verified when it was found: its key, its kind, its files and where they are.
///
/// The store never rewrites a published file, so the paths stay valid for as long as the artifact is kept.
///
/// Example:
///     >>> artifact = store.artifact(key)
///     >>> artifact.path('note.txt').read_bytes()
///     b'hello'
#[pyclass(name = "Artifact", module = "thought_embeddings.store", frozen)]
pub(crate) struct PyArtifact {
  /// The Rust artifact: its manifest and its directory.
  inner: Artifact,
}

impl From<Artifact> for PyArtifact {
  fn from(inner: Artifact) -> Self {
    Self { inner }
  }
}

#[pymethods]
impl PyArtifact {
  /// The artifact's key, 64 hex characters.
  #[getter]
  fn key(&self) -> super::PyKey {
    super::PyKey(self.inner.key())
  }

  /// What the artifact is, such as `'demo.note'`.
  #[getter]
  fn kind(&self) -> &str {
    &self.inner.manifest.recipe.kind
  }

  /// The artifact's directory in the local store.
  #[getter]
  fn dir(&self) -> PathBuf {
    self.inner.dir.clone()
  }

  /// The artifact's files, as paths inside it, sorted.
  #[getter]
  fn files(&self) -> Vec<String> {
    self.inner.manifest.files.iter().map(|file| file.path.clone()).collect()
  }

  /// Finds one of the artifact's files, without touching the disk.
  ///
  /// Args:
  ///     name: The file's path inside the artifact, as `files` lists it.
  ///
  /// Returns:
  ///     The file's absolute path; a name the artifact does not hold gives a path that does not exist.
  ///
  /// Raises:
  ///     StoreError: `name` is absolute or leaves the artifact.
  ///
  /// Example:
  ///     >>> store.artifact(key).path('note.txt').name
  ///     'note.txt'
  fn path(&self, name: &str) -> PyResult<PathBuf> {
    self.inner.path(name).map_err(to_py)
  }

  /// The artifact as its kind and the start of its key: `Artifact(kind='demo.note', key='5c1f0a9e...')`.
  ///
  /// Returns:
  ///     The text, with the kind quoted as Python quotes a string.
  ///
  /// Example:
  ///     >>> store.artifact(key)
  ///     Artifact(kind='demo.note', key='5c1f0a9e...')
  fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
    let key = self.inner.key().to_hex();

    Ok(format!(
      "Artifact(kind={}, key='{}...')",
      crate::convert::repr(py, self.kind())?,
      &key[..8],
    ))
  }
}
