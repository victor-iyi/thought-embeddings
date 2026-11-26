//! The `compute` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// Devices: which this build can open, one resolved by name, and a device warmed for an experiment.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod compute {
  /// A backend a device name can start with.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Backend: crate::choice::Alias<the::compute::Backend> = crate::choice::Alias::NEW;
  /// The precision a recipe can ask for; `f32` is the one this phase runs.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Precision: crate::choice::Alias<the::compute::Precision> = crate::choice::Alias::NEW;
  /// A float type a device computes in.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const FloatKind: crate::choice::Alias<the::compute::FloatKind> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::compute::{ComputeError, devices, resolve, start_warm, warm};
  use the::compute::{Backend, Precision};

  /// Every backend a device name can start with, compiled into this build or not.
  #[pymodule_export]
  const BACKENDS: crate::choice::Names<Backend> = crate::choice::Names::ALL;
  /// The backends compiled into this build, in the order `auto` tries them.
  #[pymodule_export]
  const BUILT: crate::choice::Names<Backend> = crate::choice::Names::of(the::compute::BUILT);
  /// The precisions a recipe can ask for; `f32` is the one this phase runs.
  #[pymodule_export]
  const PRECISIONS: crate::choice::Names<Precision> = crate::choice::Names::ALL;
}
