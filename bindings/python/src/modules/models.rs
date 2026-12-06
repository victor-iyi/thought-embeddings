//! The `models` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// The model registry and each model's Hub files as store artifacts.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod models {
  /// How far a registry entry has been checked.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const ModelStatus: crate::choice::Alias<the::hub::source::Status> = crate::choice::Alias::NEW;
  /// What a registry entry is used for.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const ModelRole: crate::choice::Alias<the::hub::source::Role> = crate::choice::Alias::NEW;
  /// The class of a model's licence.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const LicenseClass: crate::choice::Alias<the::hub::source::LicenseClass> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::models::{
    ModelError, add, entry, fetch, parity, pin, registry, start_add, start_fetch, start_parity, start_pin,
    start_verify, status, status_many, verify,
  };
  use the::hub::source::{Role, Status};

  /// How far an entry has been checked: `candidate`, `pinned`, `verified`.
  #[pymodule_export]
  const STATUSES: crate::choice::Names<Status> = crate::choice::Names::ALL;
  /// What an entry is used for: `text-encoder`, `static-embedding`, `tokenizer`, `language-model`.
  #[pymodule_export]
  const ROLES: crate::choice::Names<Role> = crate::choice::Names::ALL;
}
