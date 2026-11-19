//! The element types and the borrowed tensor every writer of this crate takes, with the checks on both.

use crate::FormatsError;

/// The element types every writer of this crate accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
  /// Every element type, in declaration order.
  pub const ALL: [Self; 10] = [
    Self::F64,
    Self::F32,
    Self::F16,
    Self::Bf16,
    Self::I64,
    Self::I32,
    Self::I16,
    Self::I8,
    Self::U8,
    Self::Bool,
  ];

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

  /// The lowercase name every report of this crate uses (`"f32"`, `"bf16"`, `"bool"`).
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::F64 => "f64",
      Self::F32 => "f32",
      Self::F16 => "f16",
      Self::Bf16 => "bf16",
      Self::I64 => "i64",
      Self::I32 => "i32",
      Self::I16 => "i16",
      Self::I8 => "i8",
      Self::U8 => "u8",
      Self::Bool => "bool",
    }
  }

  /// The element type a [`name`](Self::name) names, ignoring case; `None` for any other name.
  #[must_use]
  pub fn from_name(name: &str) -> Option<Self> {
    Self::ALL
      .into_iter()
      .find(|dtype| dtype.name().eq_ignore_ascii_case(name))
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
  use super::{Dtype, TensorView};

  #[test]
  fn every_dtype_name_reads_back_as_the_same_dtype() {
    for dtype in Dtype::ALL {
      assert_eq!(Dtype::from_name(dtype.name()), Some(dtype));
      assert_eq!(
        Dtype::from_name(&dtype.name().to_uppercase()),
        Some(dtype),
        "case is ignored"
      );
    }

    assert_eq!(Dtype::from_name("f8_e4m3"), None);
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
