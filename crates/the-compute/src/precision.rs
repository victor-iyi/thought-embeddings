//! The numeric precisions a model can run at, and how one is chosen: `Precision` and the plan a device makes of it.
//!
//! Only `f32` is enabled. A reduced precision is refused with the list of what it still lacks, so a recipe can name
//! it now and the model definition never changes when it is enabled.

use burn::tensor::FloatDType;
use serde::{Deserialize, Serialize};
use the_store::Closed;

use crate::device::DeviceId;
use crate::error::ComputeError;

/// The precision a recipe asks for, named `f32`, `f16`, `bf16`. Keyed: it changes the numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
  /// Single precision throughout: the one precision enabled.
  F32,
  /// Half-precision activations over f32 master weights: refused for now.
  F16,
  /// Brain-float activations over f32 master weights: refused for now.
  Bf16,
}

impl Precision {
  /// What a reduced precision still lacks before a device may run it; empty for `f32`.
  #[must_use]
  pub const fn missing(self) -> &'static str {
    match self {
      Self::F32 => "",
      Self::F16 => {
        "it needs the precision check (a gradient cosine against f32 of at least 0.999 for every parameter tensor and \
         a step at least 1.3 times faster, on the real batch shape) and a dynamic loss scaler in the training step; \
         neither is built"
      }
      Self::Bf16 => {
        "it needs the precision check (a gradient cosine against f32 of at least 0.999 for every parameter tensor and \
         a step at least 1.3 times faster, on the real batch shape), which is not built"
      }
    }
  }
}

/// A floating-point type a device computes in, as [`DeviceIdentity::floats`](crate::DeviceIdentity::floats) lists
/// them; `ALL` is widest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum FloatKind {
  /// 64-bit: reference tests only.
  F64,
  /// 32-bit.
  F32,
  /// IEEE half precision.
  F16,
  /// Brain float.
  Bf16,
}

impl FloatKind {
  /// Burn's dtype for this kind.
  #[must_use]
  pub const fn dtype(self) -> FloatDType {
    match self {
      Self::F64 => FloatDType::F64,
      Self::F32 => FloatDType::F32,
      Self::F16 => FloatDType::F16,
      Self::Bf16 => FloatDType::BF16,
    }
  }
}

/// What a device will run for a wanted precision: the compute dtype of activations and the loss scale.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PrecisionPlan {
  /// The dtype activations are computed in; reductions, master weights and optimiser state stay `f32`.
  pub compute: FloatKind,
  /// The factor the loss is multiplied by before the backward pass; `1.0` when no scaling is needed.
  pub loss_scale: f32,
}

/// The plan for `wanted` on the device named `device`: `f32` is planned, a reduced precision refused.
pub(crate) fn plan(wanted: Precision, device: DeviceId) -> Result<PrecisionPlan, ComputeError> {
  match wanted {
    Precision::F32 => Ok(PrecisionPlan {
      compute: FloatKind::F32,
      loss_scale: 1.0,
    }),
    Precision::F16 | Precision::Bf16 => Err(ComputeError::PrecisionGate {
      precision: wanted,
      device,
    }),
  }
}
