//! The `ingest` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// The ingest engine, for any implemented dataset: fetch, build once, verify, and the source index.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod ingest {
  /// Whether a unit's native digest was compared with the independent reference, and how it came out.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const ParityState: crate::choice::Alias<the::ingest::ParityState> = crate::choice::Alias::NEW;
  /// How `fetch` obtained a file.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const FetchOutcome: crate::choice::Alias<the::ingest::Fetched> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::ingest::{
    IngestError, build, fetch, probe, require_verified, source_index, start_build, start_fetch, start_source_index,
    start_verify, verify,
  };

  /// The ids of the implemented datasets.
  #[pymodule_export]
  const DATASETS: &[&str] = the::data::IMPLEMENTED;
}
