//! A weight file's tensors as arrays: decoded into memory of their own, or, where the file's bytes already are the
//! values, handed out in place.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use the::formats::Dtype;

use super::loaded::{Entry, Held};
use crate::arrays::bytes_as;
use crate::view::{NdArray, array_shaped};

/// Hands `values` to Python as a read-only array of exactly `shape`.
///
/// A macro, not a function, because the element trait belongs to the view module and is named by no one else.
macro_rules! owned {
  ($py:expr, $values:expr, $shape:expr) => {{
    let values = Arc::new($values);
    let made: NdArray<'_, _> = array_shaped($py, &values, |values| Ok(values.as_slice()), $shape)?;
    let Ok(made) = made.into_pyobject($py);

    made
  }};
}

/// One tensor's values, widened to a type an array holds.
pub(super) enum Values {
  /// `f32`, and the 16-bit floats widened to it.
  F32(Vec<f32>),
  /// `f64`.
  F64(Vec<f64>),
  /// `i64`, and the narrower signed integers widened to it.
  I64(Vec<i64>),
  /// `u8` and booleans.
  U8(Vec<u8>),
}

impl Values {
  /// The values of a tensor of `dtype` whose little-endian bytes are `data`.
  pub(super) fn of(dtype: Dtype, data: &[u8]) -> Self {
    match dtype {
      Dtype::F32 => Self::F32(as_f32(data)),
      Dtype::F16 => Self::F32(as_f32_from(data, half)),
      Dtype::Bf16 => Self::F32(as_f32_from(data, bfloat)),
      Dtype::F64 => Self::F64(data.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect()),
      Dtype::I64 => Self::I64(data.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect()),
      Dtype::I32 => Self::I64(
        data
          .as_chunks::<4>()
          .0
          .iter()
          .map(|c| i64::from(i32::from_le_bytes(*c)))
          .collect(),
      ),
      Dtype::I16 => Self::I64(
        data
          .as_chunks::<2>()
          .0
          .iter()
          .map(|c| i64::from(i16::from_le_bytes(*c)))
          .collect(),
      ),
      Dtype::I8 => Self::I64(data.iter().map(|&byte| i64::from(byte.cast_signed())).collect()),
      Dtype::U8 | Dtype::Bool => Self::U8(data.to_vec()),
    }
  }

  /// The values as a read-only array of `shape`, which they own.
  ///
  /// # Errors
  ///
  /// `ValueError` when `shape` does not hold the values; whatever `numpy.asarray` raises.
  pub(super) fn into_array<'py>(self, py: Python<'py>, shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    Ok(match self {
      Self::F32(values) => owned!(py, values, shape),
      Self::F64(values) => owned!(py, values, shape),
      Self::I64(values) => owned!(py, values, shape),
      Self::U8(values) => owned!(py, values, shape),
    })
  }
}

/// How one tensor of a `tensors` call comes out.
enum Decoded {
  /// Viewed in place over the file's bytes, as this NumPy dtype.
  InPlace(&'static str),
  /// Decoded into values of its own.
  Owned(Values),
}

/// The shape a tensor's array has: its dimensions, and one element for a scalar.
pub(super) fn shape_of(entry: &Entry) -> Vec<usize> {
  match entry.shape.as_slice() {
    [] => vec![1],
    dims => dims
      .iter()
      .map(|&dim| usize::try_from(dim).unwrap_or(usize::MAX))
      .collect(),
  }
}

/// The NumPy dtype a tensor is viewed as in place, or None when its bytes must be decoded.
///
/// In place means the bytes in the file already are the array's values: a type the decode leaves unchanged, read on a
/// little-endian host, whose first byte (`base` is the file's first byte) sits at a multiple of its width.
fn in_place(entry: &Entry, base: usize) -> Option<&'static str> {
  let (dtype, width) = match entry.dtype {
    Dtype::F32 => ("float32", 4),
    Dtype::F64 => ("float64", 8),
    Dtype::I64 => ("int64", 8),
    Dtype::U8 | Dtype::Bool => ("uint8", 1),
    _ => return None,
  };

  (cfg!(target_endian = "little") && (base + entry.start).is_multiple_of(width)).then_some(dtype)
}

/// The tensors named (every tensor, in file order, when None) as a dict of arrays, by name.
///
/// Every tensor that must be decoded is decoded on the pool with the interpreter released, each into its own vector,
/// collected in the order asked; the arrays are made after, with the interpreter held. A tensor viewed in place is a
/// read-only array over the file's bytes that keeps them alive.
///
/// # Errors
///
/// `KeyError` for a name the file lacks, before anything is decoded; whatever NumPy raises.
pub(super) fn tensors<'py>(
  py: Python<'py>,
  held: &Arc<Held>,
  names: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
  let picked: Vec<(usize, &Entry)> = match names {
    Some(names) => names.iter().map(|name| held.place(name)).collect::<PyResult<_>>()?,
    None => held.tensors.iter().enumerate().collect(),
  };
  let base = held.bytes.as_ptr() as usize;

  let decoded: Vec<Decoded> = py.detach(|| {
    picked
      .par_iter()
      .map(|&(_, entry)| match in_place(entry, base) {
        Some(dtype) => Decoded::InPlace(dtype),
        None => Decoded::Owned(Values::of(entry.dtype, held.data(entry))),
      })
      .collect()
  });

  let found = PyDict::new(py);

  for (&(at, entry), decoded) in picked.iter().zip(decoded) {
    let shape = shape_of(entry);

    let made = match decoded {
      Decoded::InPlace(dtype) => bytes_as(py, held, |held| Ok(held.data_at(at)), dtype, &shape)?,
      Decoded::Owned(values) => values.into_array(py, &shape)?,
    };

    found.set_item(&entry.name, made)?;
  }

  Ok(found)
}

/// Little-endian `f32`s.
fn as_f32(data: &[u8]) -> Vec<f32> {
  data
    .as_chunks::<4>()
    .0
    .iter()
    .map(|chunk| f32::from_le_bytes(*chunk))
    .collect()
}

/// Little-endian 16-bit floats, widened by `widen`.
fn as_f32_from(data: &[u8], widen: fn(u16) -> f32) -> Vec<f32> {
  data
    .as_chunks::<2>()
    .0
    .iter()
    .map(|chunk| widen(u16::from_le_bytes(*chunk)))
    .collect()
}

/// A bfloat16 as the `f32` with the same top sixteen bits.
fn bfloat(bits: u16) -> f32 {
  f32::from_bits(u32::from(bits) << 16)
}

/// An IEEE half precision float as an `f32`, exactly.
fn half(bits: u16) -> f32 {
  let sign = u32::from(bits >> 15) << 31;
  let exponent = u32::from((bits >> 10) & 0x1f);
  let fraction = u32::from(bits & 0x3ff);

  match exponent {
    // Zero and subnormals: `fraction * 2^-24`, exact in `f32`.
    0 => {
      let magnitude = f32::from(bits & 0x3ff) * 2.0_f32.powi(-24);

      if sign == 0 { magnitude } else { -magnitude }
    }
    // Infinities and NaNs keep their fraction.
    0x1f => f32::from_bits(sign | 0x7f80_0000 | (fraction << 13)),
    // Normal numbers: rebias 15 to 127.
    _ => f32::from_bits(sign | ((exponent + 112) << 23) | (fraction << 13)),
  }
}
