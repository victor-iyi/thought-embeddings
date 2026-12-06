//! The `weights` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// The weight containers: what each holds, a file's contents, a run's weights written out, tensors read back.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod weights {
  /// A weight container.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Format: crate::choice::Alias<the::nn::weights::Format> = crate::choice::Alias::NEW;
  /// Which names a file's tensors carry: Burn's paths and layouts, or PyTorch's.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Naming: crate::choice::Alias<the::nn::weights::Naming> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::weights::{PyWeights, WeightsError, export, formats, inspect, load, start_export};
  use the::nn::weights::{Format, Naming};

  /// The containers: `bpk`, `safetensors`, `torch`, `onnx`.
  #[pymodule_export]
  const FORMATS: crate::choice::Names<Format> = crate::choice::Names::ALL;
  /// The tensor names a container can carry: `burn` or `torch`.
  #[pymodule_export]
  const NAMINGS: crate::choice::Names<Naming> = crate::choice::Names::ALL;
}
