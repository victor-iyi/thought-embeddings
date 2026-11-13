//! Encoding the messages of an object header, and numeric data as little-endian bytes.
//!
//! The messages are the dataspace, the compact layout, the attribute and the datatype.

use crate::mat::Data;

/// An attribute to write: name, datatype message, dataspace dims, raw data.
pub(super) struct Attr {
  /// Its name.
  pub(super) name: &'static str,
  /// Its datatype message.
  pub(super) dtype: Vec<u8>,
  /// Its dims (empty for a scalar).
  pub(super) dims: Vec<u64>,
  /// Its data.
  pub(super) data: Vec<u8>,
}

/// A version 1 dataspace message of `dims`.
pub(super) fn dataspace(dims: &[u64]) -> Vec<u8> {
  let mut out = vec![1, u8::try_from(dims.len()).unwrap_or(u8::MAX), 0, 0, 0, 0, 0, 0];

  for d in dims {
    out.extend_from_slice(&d.to_le_bytes());
  }

  out
}

/// A compact layout message holding `bytes`.
pub(super) fn compact(bytes: &[u8]) -> std::io::Result<Vec<u8>> {
  let size = u16::try_from(bytes.len()).map_err(|_| std::io::Error::other("too large for a compact dataset"))?;
  let mut out = vec![3, 0];
  out.extend_from_slice(&size.to_le_bytes());
  out.extend_from_slice(bytes);

  Ok(out)
}

/// A version 1 attribute message.
pub(super) fn attribute(attr: &Attr) -> Vec<u8> {
  let pad = |v: &mut Vec<u8>| {
    while !v.len().is_multiple_of(8) {
      v.push(0);
    }
  };

  let space = dataspace(&attr.dims);
  let mut name = attr.name.as_bytes().to_vec();
  name.push(0);

  let mut out = vec![1, 0];
  out.extend_from_slice(&u16::try_from(name.len()).unwrap_or(u16::MAX).to_le_bytes());
  out.extend_from_slice(&u16::try_from(attr.dtype.len()).unwrap_or(u16::MAX).to_le_bytes());
  out.extend_from_slice(&u16::try_from(space.len()).unwrap_or(u16::MAX).to_le_bytes());

  for part in [&name, &attr.dtype, &space] {
    out.extend_from_slice(part);
    pad(&mut out);
  }

  out.extend_from_slice(&attr.data);

  out
}

/// A scalar fixed-length string attribute.
pub(super) fn string_attr(name: &'static str, text: &str) -> Attr {
  Attr {
    name,
    dtype: string_dtype(text.len()),
    dims: Vec::new(),
    data: text.as_bytes().to_vec(),
  }
}

/// A scalar `int32` attribute.
pub(super) fn int_attr(name: &'static str, value: i32) -> Attr {
  Attr {
    name,
    dtype: int_dtype(4, true),
    dims: Vec::new(),
    data: value.to_le_bytes().to_vec(),
  }
}

/// A scalar `uint8` attribute.
pub(super) fn uint8_attr(name: &'static str, value: u8) -> Attr {
  Attr {
    name,
    dtype: int_dtype(1, false),
    dims: Vec::new(),
    data: vec![value],
  }
}

/// A fixed-length string datatype of `size` bytes.
pub(super) fn string_dtype(size: usize) -> Vec<u8> {
  let mut out = vec![0x13, 0, 0, 0];
  out.extend_from_slice(&u32::try_from(size).unwrap_or(u32::MAX).to_le_bytes());

  out
}

/// A little-endian integer datatype.
pub(super) fn int_dtype(size: u16, signed: bool) -> Vec<u8> {
  let mut out = vec![0x10, if signed { 0b1000 } else { 0 }, 0, 0];
  out.extend_from_slice(&u32::from(size).to_le_bytes());
  out.extend_from_slice(&0_u16.to_le_bytes());
  out.extend_from_slice(&(size * 8).to_le_bytes());

  out
}

/// An object reference datatype.
pub(super) fn reference_dtype() -> Vec<u8> {
  let mut out = vec![0x17, 0, 0, 0];
  out.extend_from_slice(&8_u32.to_le_bytes());

  out
}

/// The datatype and little-endian bytes of numeric data.
pub(super) fn numeric(data: &Data) -> (Vec<u8>, Vec<u8>) {
  /// Little-endian bytes of a slice of numbers.
  fn le<T: Copy, const N: usize>(values: &[T], f: fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| f(v)).collect()
  }

  let float = |size: u32| {
    let (sign, exp_at, exp, mant, bias) = if size == 4 {
      (31, 23, 8, 23, 127_u32)
    } else {
      (63, 52, 11, 52, 1023)
    };

    let mut out = vec![0x11, 0x20, sign, 0];
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&0_u16.to_le_bytes());
    out.extend_from_slice(&(u16::try_from(size).unwrap_or(0) * 8).to_le_bytes());
    out.extend_from_slice(&[exp_at, exp, 0, mant]);
    out.extend_from_slice(&bias.to_le_bytes());

    out
  };

  match data {
    Data::F64(v) => (float(8), le(v, f64::to_le_bytes)),
    Data::F32(v) => (float(4), le(v, f32::to_le_bytes)),
    Data::I8(v) => (int_dtype(1, true), le(v, i8::to_le_bytes)),
    Data::U8(v) => (int_dtype(1, false), v.clone()),
    Data::I16(v) => (int_dtype(2, true), le(v, i16::to_le_bytes)),
    Data::U16(v) => (int_dtype(2, false), le(v, u16::to_le_bytes)),
    Data::I32(v) => (int_dtype(4, true), le(v, i32::to_le_bytes)),
    Data::U32(v) => (int_dtype(4, false), le(v, u32::to_le_bytes)),
    Data::I64(v) => (int_dtype(8, true), le(v, i64::to_le_bytes)),
    Data::U64(v) => (int_dtype(8, false), le(v, u64::to_le_bytes)),
  }
}
