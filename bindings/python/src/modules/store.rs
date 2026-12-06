//! The `store` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// The content-addressed store.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod store {
  /// How an artifact was obtained: created now, or found (`hit`, `fetched`, `raced`).
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Outcome: crate::choice::Alias<the::store::Outcome> = crate::choice::Alias::NEW;
  /// How an artifact passed a check: its files `hashed`, or their recorded stamps vouching for them.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Verification: crate::choice::Alias<the::store::Verification> = crate::choice::Alias::NEW;
  /// An artifact's key: 64 lowercase hex characters.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Key: crate::store::KeyAlias = crate::store::KeyAlias;

  #[pymodule_export]
  use crate::store::{PyArtifact, PyStore, StoreError, StoreStatus};
}
