//! The element types and the borrowed tensor every writer of this crate takes, with the checks on both.

use std::fmt;

use serde::{Serialize, Serializer};
use the_store::Closed;

use crate::FormatsError;

/// The element types every writer of this crate accepts, named in lowercase as every report of this crate names them
/// (`f32`, `bf16`, `bool`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Closed)]
#[closed(rename_all = "lowercase")]
pub enum Dtype {
  /// 64-bit float.
  F64,
  /// 32-bit float.
  F32,
  /// IEEE 754 half precision.
  F16,
  /// bfloat16.
  Bf16,
  /// 64-bit signed integer.
  I64,
  /// 32-bit signed integer.
  I32,
  /// 16-bit signed integer.
  I16,
  /// 8-bit signed integer.
  I8,
  /// 8-bit unsigned integer.
  U8,
  /// A boolean, one byte each (0 or 1).
  Bool,
}

impl Dtype {
  /// Bytes per element.
  #[must_use]
  pub const fn size(self) -> u64 {
    match self {
      Self::F64 | Self::I64 => 8,
      Self::F32 | Self::I32 => 4,
      Self::F16 | Self::Bf16 | Self::I16 => 2,
      Self::I8 | Self::U8 | Self::Bool => 1,
    }
  }
}

/// An element type as a file names it: a [`Dtype`], or, for a type with none, the container's own name in lowercase
/// (`f8_e4m3`, `u32`, `onnx13`).
///
/// # Examples
///
/// ```
/// use the_formats::{Dtype, ElemType};
///
/// assert_eq!(ElemType::from_name("bf16"), Dtype::Bf16);
/// assert_eq!(ElemType::from_name("f8_e4m3").to_string(), "f8_e4m3");
/// assert_eq!(ElemType::from_name("f8_e4m3").known(), None);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ElemType {
  /// A type every writer of this crate accepts.
  Known(Dtype),
  /// Any other type, by the container's name for it.
  Other(Box<str>),
}

impl ElemType {
  /// The element type a lowercase name names: [`ElemType::Known`] for a [`Dtype`]'s name, else
  /// [`ElemType::Other`].
  #[must_use]
  pub fn from_name(name: &str) -> Self {
    Dtype::from_name(name).map_or_else(|| Self::Other(name.into()), Self::Known)
  }

  /// The [`Dtype`], when the type has one.
  #[must_use]
  pub const fn known(&self) -> Option<Dtype> {
    match self {
      Self::Known(dtype) => Some(*dtype),
      Self::Other(_) => None,
    }
  }

  /// The lowercase name: the [`Dtype`]'s, or the container's own.
  #[must_use]
  pub fn name(&self) -> &str {
    match self {
      Self::Known(dtype) => dtype.name(),
      Self::Other(name) => name,
    }
  }
}

impl From<Dtype> for ElemType {
  fn from(dtype: Dtype) -> Self {
    Self::Known(dtype)
  }
}

impl PartialEq<Dtype> for ElemType {
  fn eq(&self, dtype: &Dtype) -> bool {
    self.known() == Some(*dtype)
  }
}

impl fmt::Display for ElemType {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.pad(self.name())
  }
}

impl Serialize for ElemType {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(self.name())
  }
}

/// A contiguous, row-major, little-endian tensor borrowed from the caller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorView<'a> {
  /// The tensor's path, such as `encoder.layers.0.norm.weight`.
  pub name: &'a str,
  /// The element type.
  pub dtype: Dtype,
  /// The dimensions, outermost first; empty for a scalar.
  pub shape: &'a [u64],
  /// The elements, `shape`'s product times `dtype.size()` bytes.
  pub bytes: &'a [u8],
}

impl TensorView<'_> {
  /// The number of elements, or `None` when the product of the dimensions overflows.
  #[must_use]
  pub fn numel(&self) -> Option<u64> {
    element_count(self.shape)
  }

  /// Checks that the bytes hold exactly the elements the shape and type call for.
  ///
  /// # Errors
  ///
  /// [`FormatsError::Tensor`] when the shape overflows or the byte count differs.
  pub fn validate(&self) -> Result<(), FormatsError> {
    let expected = self.numel().and_then(|numel| numel.checked_mul(self.dtype.size()));

    match expected {
      Some(expected) if expected == self.bytes.len() as u64 => Ok(()),
      Some(expected) => Err(FormatsError::tensor(
        self.name,
        format!(
          "holds {} bytes; shape {:?} of {} needs {expected}",
          self.bytes.len(),
          self.shape,
          self.dtype.name()
        ),
      )),
      None => Err(FormatsError::tensor(
        self.name,
        format!("shape {:?} overflows a 64-bit element count", self.shape),
      )),
    }
  }
}

/// Checks every tensor a writer was given: its bytes agree with its shape, and no name is used twice.
pub(crate) fn validate_all(tensors: &[TensorView<'_>]) -> Result<(), FormatsError> {
  for tensor in tensors {
    tensor.validate()?;
  }

  let mut names: Vec<&str> = tensors.iter().map(|tensor| tensor.name).collect();
  names.sort_unstable();
  match names.windows(2).find(|pair| pair[0] == pair[1]) {
    Some(pair) => Err(FormatsError::tensor(pair[0], "the name is used twice")),
    None => Ok(()),
  }
}

/// The element count of `shape`, or `None` when it overflows.
pub(crate) fn element_count(shape: &[u64]) -> Option<u64> {
  shape.iter().try_fold(1_u64, |total, &dim| total.checked_mul(dim))
}

#[cfg(test)]
mod tests {
  use super::{Dtype, ElemType, TensorView};

  #[test]
  fn every_dtype_keeps_its_lowercase_name() {
    assert_eq!(
      Dtype::NAMES,
      ["f64", "f32", "f16", "bf16", "i64", "i32", "i16", "i8", "u8", "bool"]
    );

    for dtype in Dtype::ALL {
      assert_eq!(Dtype::from_name(dtype.name()), Some(dtype));
      assert_eq!(ElemType::from_name(dtype.name()), ElemType::Known(dtype));
    }

    assert_eq!(Dtype::from_name("f8_e4m3"), None);
    assert_eq!(Dtype::from_name("F32"), None, "a name is lowercase");
    assert_eq!(ElemType::from_name("f8_e4m3"), ElemType::Other("f8_e4m3".into()));
  }

  #[test]
  fn a_view_whose_bytes_disagree_with_its_shape_is_refused() {
    let bytes = [0_u8; 7];
    let short = TensorView {
      name: "w",
      dtype: Dtype::F32,
      shape: &[2],
      bytes: &bytes,
    };
    let huge = TensorView {
      name: "w",
      dtype: Dtype::F32,
      shape: &[u64::MAX, 2],
      bytes: &bytes,
    };

    let message = |view: TensorView<'_>| view.validate().err().map_or_default(|error| error.to_string());

    assert!(message(short).contains("needs 8"));
    assert!(message(huge).contains("overflows"));
    assert!(
      TensorView {
        shape: &[7],
        dtype: Dtype::U8,
        ..short
      }
      .validate()
      .is_ok()
    );
  }
}
