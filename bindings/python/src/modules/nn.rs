//! The `nn` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// What a recipe's model costs in closed form, and a finished run's held-out embeddings.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod nn {
  /// Which model a recipe's `model` slot names.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const ModelKind: crate::choice::Alias<the::nn::config::ModelKind> = crate::choice::Alias::NEW;
  /// Which readings of a run's fold `embed` returns.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const EmbedRole: crate::choice::Alias<the::train::EmbedRole> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::nn::{NnError, PyEmbedded, cost, describe, embed, start_embed, train_demo};

  /// The models a recipe can name: `encoder` and `windowed`.
  #[pymodule_export]
  const KINDS: crate::choice::Names<the::nn::config::ModelKind> = crate::choice::Names::ALL;
  /// The roles `embed` takes: `train`, `validation`, `test` and `all`.
  #[pymodule_export]
  const ROLES: crate::choice::Names<the::train::EmbedRole> = crate::choice::Names::ALL;
}
