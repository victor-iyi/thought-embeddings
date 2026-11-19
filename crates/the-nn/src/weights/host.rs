//! A module's tensors as host bytes, the input of every writer and of the weights digest.

use burn::module::Module;
use burn::store::ModuleSnapshot;
use burn::store::burn_pack::Tensor as PackTensor;
use burn::tensor::{BoolStore, Bytes, DType};
use the_formats::{Dtype, TensorView};
use the_store::Key;

use super::WeightsError;
use crate::error::NnError;

/// One tensor read back to the host: its path, element type, shape, parameter id and little-endian bytes.
#[derive(Clone, Debug)]
pub struct OwnedTensor {
  /// The tensor's path in the module (or in a file, after an adapter renamed it).
  pub path: String,
  /// Its element type.
  pub dtype: Dtype,
  /// Its dimensions, outermost first.
  pub shape: Vec<u64>,
  /// The id of the parameter it was read from, when it was read from a module.
  pub param_id: Option<u64>,
  /// Its elements, row-major and little-endian.
  pub bytes: Bytes,
}

impl OwnedTensor {
  /// The tensor as a view the containers of `the_formats` take.
  #[must_use]
  pub fn view(&self) -> TensorView<'_> {
    TensorView {
      name: &self.path,
      dtype: self.dtype,
      shape: &self.shape,
      bytes: &self.bytes,
    }
  }
}

/// The module's tensors as host views, in path order, under Burn's names and layouts.
///
/// This is the input of every writer and of the weights digest. Each tensor is read back from its device once.
///
/// # Errors
///
/// [`WeightsError::Tensor`] when a tensor cannot be read back, and [`WeightsError::Dtype`] for an element type no
/// container holds (quantized, unsigned wider than a byte).
pub fn tensors<M: Module>(model: &M) -> Result<Vec<OwnedTensor>, NnError> {
  collected(model.collect(None, None, false))
}

/// Collected tensors read back to the host, sorted by path.
pub(super) fn collected(tensors: Vec<PackTensor>) -> Result<Vec<OwnedTensor>, NnError> {
  let mut owned = tensors.into_iter().map(owned).collect::<Result<Vec<_>, _>>()?;
  owned.sort_unstable_by(|a, b| a.path.cmp(&b.path));

  Ok(owned)
}

/// One collected tensor read back to the host.
pub(super) fn owned(tensor: PackTensor) -> Result<OwnedTensor, NnError> {
  let dtype = to_dtype(&tensor.name, tensor.dtype)?;
  let path = tensor.name.clone();
  let (path, _, shape, param_id, bytes) = tensor.into_parts().map_err(|error| WeightsError::Tensor {
    path,
    reason: error.to_string(),
  })?;

  Ok(OwnedTensor {
    path,
    dtype,
    shape: shape.iter().map(|&dim| dim as u64).collect(),
    param_id,
    bytes,
  })
}

/// The weights digest of tensors under Burn's names.
pub(super) fn digest(tensors: &[OwnedTensor]) -> Key {
  the_formats::digest::tensors(tensors.iter().map(OwnedTensor::view))
}

/// The container element type of a Burn element type.
pub(super) fn to_dtype(path: &str, dtype: DType) -> Result<Dtype, NnError> {
  Ok(match dtype {
    DType::F64 => Dtype::F64,
    // Flex32 is a float kept in f32 bytes.
    DType::F32 | DType::Flex32 => Dtype::F32,
    DType::F16 => Dtype::F16,
    DType::BF16 => Dtype::Bf16,
    DType::I64 => Dtype::I64,
    DType::I32 => Dtype::I32,
    DType::I16 => Dtype::I16,
    DType::I8 => Dtype::I8,
    DType::U8 => Dtype::U8,
    DType::Bool(BoolStore::Native | BoolStore::U8) => Dtype::Bool,
    other => {
      return Err(
        WeightsError::Dtype {
          path: path.to_owned(),
          dtype: format!("{other:?}"),
        }
        .into(),
      );
    }
  })
}

/// The Burn element type of a container element type.
pub(super) const fn to_burn(dtype: Dtype) -> DType {
  match dtype {
    Dtype::F64 => DType::F64,
    Dtype::F32 => DType::F32,
    Dtype::F16 => DType::F16,
    Dtype::Bf16 => DType::BF16,
    Dtype::I64 => DType::I64,
    Dtype::I32 => DType::I32,
    Dtype::I16 => DType::I16,
    Dtype::I8 => DType::I8,
    Dtype::U8 => DType::U8,
    Dtype::Bool => DType::Bool(BoolStore::Native),
  }
}
