//! The loader: a registry entry's files from the store, read into a module, with the three checks of every load.
//!
//! A load must be complete and of the asked dtype, and it says so in a [`LoadReport`] that the targets' card keeps:
//!
//! 1. every parameter of the module found a tensor (nothing missing);
//! 2. every tensor of the file was used, except the ones [`ALLOWED_UNUSED`](crate::bert::ALLOWED_UNUSED) names;
//! 3. every float parameter has the dtype asked for. Burn keeps a file's own dtype when no cast adapter is given and
//!    says nothing, so this is checked on the module itself after the load.

mod files;
mod shapes;

use std::path::Path;

use burn::store::burn_pack::Tensor as PackTensor;
use burn::store::{FloatCastAdapter, ModuleAdapter as _, ModuleSnapshot as _, PyTorchToBurnAdapter, SafetensorsStore};
use burn::tensor::DType;
use serde::{Deserialize, Serialize};
use the_compute::FloatKind;

use crate::TextError;
use crate::bert::{BertFamily, hf_remapper, is_allowed_unused};

pub use files::ModelFiles;
pub(crate) use files::pooling_of;
pub use shapes::{STATIC_TENSOR, Shapes};

/// Whether float tensors are cast to the asked dtype as they are read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Cast {
  /// Cast every float tensor to the asked dtype: the one setting an encoder is built with.
  #[default]
  ToRequested,
  /// Keep the file's dtype. Only the control that proves the dtype check fires uses it.
  Never,
}

/// What a load applied and left over: recorded in the targets' card and the parity record.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadReport {
  /// The number of tensors read into parameters.
  pub applied: usize,
  /// Parameters that found no tensor; empty after a load that passed.
  pub missing: Vec<String>,
  /// Tensors of the file no parameter used; within the allowed set after a load that passed.
  pub unused: Vec<String>,
  /// The dtype every float parameter has, written by its name (`f32`).
  pub dtype: FloatKind,
  /// The number of values the module's parameters hold.
  pub parameters: usize,
}

/// The name a report and an error give a dtype: Burn's variant in lowercase (`f32`, `bf16`).
///
/// # Examples
///
/// Private; [`TextError::WrongDtype`]'s message shows it, as the test
/// `a_load_that_keeps_the_files_dtype_is_refused` of `tests/bert.rs` checks.
pub(crate) fn dtype_name(dtype: DType) -> String {
  format!("{dtype:?}").to_ascii_lowercase()
}

/// Reads the Hugging Face safetensors file at `path` into `module`, then checks the load.
///
/// The linear weights are transposed and the layer norms renamed by `PyTorchToBurnAdapter`; with
/// [`Cast::ToRequested`] every float tensor is then cast to `dtype`.
///
/// # Errors
///
/// [`TextError::Load`] when the file cannot be read or a tensor does not fit its parameter, and the errors of
/// [`check`].
pub fn load_bert(module: &mut BertFamily, path: &Path, dtype: FloatKind, cast: Cast) -> Result<LoadReport, TextError> {
  let refuse = |reason: String| TextError::Load {
    path: path.to_owned(),
    reason,
  };
  let wanted = DType::from(dtype.dtype());

  // Partial, so a missing parameter comes back in the result and `check` names it, instead of a summary string.
  let store = SafetensorsStore::from_file(path)
    .remap(hf_remapper()?)
    .allow_partial(true);
  let mut store = match cast {
    Cast::ToRequested => store.with_from_adapter(PyTorchToBurnAdapter.chain(FloatCastAdapter::to(wanted))),
    Cast::Never => store.with_from_adapter(PyTorchToBurnAdapter),
  };

  let result = module
    .load_from(&mut store)
    .map_err(|error| refuse(error.to_string()))?;

  if !result.errors.is_empty() {
    let errors: Vec<String> = result.errors.iter().map(ToString::to_string).collect();

    return Err(refuse(errors.join("; ")));
  }

  let report = LoadReport {
    applied: result.applied.len(),
    missing: result.missing.into_iter().map(|(name, _)| name).collect(),
    unused: result.unused,
    dtype,
    parameters: 0,
  };

  check(report, path, &module.collect(None, None, false), dtype)
}

/// The three checks of a load: nothing missing, unused tensors only within the allowed set, every float parameter
/// of `dtype`. Returns the report with the parameter count filled in.
///
/// `parameters` is what the module holds after the load, as [`ModuleSnapshot::collect`](burn::store::ModuleSnapshot)
/// lists it.
///
/// # Errors
///
/// [`TextError::MissingTensors`], [`TextError::UnusedTensors`] or [`TextError::WrongDtype`], in that order.
pub fn check(
  mut report: LoadReport,
  path: &Path,
  parameters: &[PackTensor],
  dtype: FloatKind,
) -> Result<LoadReport, TextError> {
  if !report.missing.is_empty() {
    return Err(TextError::MissingTensors {
      path: path.to_owned(),
      names: report.missing,
    });
  }

  let unused: Vec<String> = report
    .unused
    .iter()
    .filter(|name| !is_allowed_unused(name))
    .cloned()
    .collect();

  if !unused.is_empty() {
    return Err(TextError::UnusedTensors {
      path: path.to_owned(),
      names: unused,
    });
  }

  let wanted = DType::from(dtype.dtype());

  if let Some(wrong) = parameters
    .iter()
    .find(|tensor| tensor.dtype.is_float() && tensor.dtype != wanted)
  {
    return Err(TextError::WrongDtype {
      name: wrong.name.clone(),
      found: wrong.dtype,
      wanted: dtype,
    });
  }

  report.parameters = parameters.iter().map(|tensor| tensor.shape.num_elements()).sum();

  Ok(report)
}

#[cfg(test)]
mod tests {
  use burn::tensor::DType;
  use the_compute::FloatKind;

  use super::{LoadReport, dtype_name};

  // Cards and parity records written before the report held a `FloatKind` named the dtype by burn's lowercased Debug
  // form; the kind's own name must be that text, or those records would no longer read.
  #[test]
  fn a_report_writes_its_dtype_as_the_records_before_it() -> Result<(), serde_json::Error> {
    for kind in FloatKind::ALL {
      assert_eq!(kind.name(), dtype_name(DType::from(kind.dtype())));
    }

    let report = LoadReport {
      applied: 3,
      missing: Vec::new(),
      unused: vec!["pooler.dense.weight".to_owned()],
      dtype: FloatKind::Bf16,
      parameters: 12,
    };
    let json = r#"{"applied":3,"missing":[],"unused":["pooler.dense.weight"],"dtype":"bf16","parameters":12}"#;

    assert_eq!(serde_json::to_string(&report)?, json);
    assert_eq!(serde_json::from_str::<LoadReport>(json)?, report);

    Ok(())
  }
}
