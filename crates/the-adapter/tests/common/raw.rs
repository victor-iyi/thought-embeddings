//! Hand-built MAT v5 elements.
//!
//! Building blocks (little-endian unless a byte order is asked for), so each test spells out exactly the bytes it
//! means.

use the_adapter::mat::testing::header;
use the_adapter::mat::{ByteOrder, DataType};

/// A normal data element: tag, payload, zero padding to 8 bytes.
pub(crate) fn element(dtype: u32, payload: &[u8]) -> Vec<u8> {
  element_in(ByteOrder::Little, dtype, payload)
}

/// [`element`] with its tag in byte order `order` (the payload is taken as given).
pub(crate) fn element_in(order: ByteOrder, dtype: u32, payload: &[u8]) -> Vec<u8> {
  let word = |value: u32| match order {
    ByteOrder::Little => value.to_le_bytes(),
    ByteOrder::Big => value.to_be_bytes(),
  };

  let mut bytes = word(dtype).to_vec();
  bytes.extend_from_slice(&word(u32::try_from(payload.len()).unwrap()));
  bytes.extend_from_slice(payload);
  bytes.resize(bytes.len().next_multiple_of(8), 0);

  bytes
}

/// The array-flags subelement of a class with a flag byte.
pub(crate) fn flags(class: u8, flag_byte: u8) -> Vec<u8> {
  element(DataType::UInt32.code(), &[class, flag_byte, 0, 0, 0, 0, 0, 0])
}

/// A dimensions subelement.
pub(crate) fn dims(values: &[i32]) -> Vec<u8> {
  element(
    DataType::Int32.code(),
    &values.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<_>>(),
  )
}

/// An array-name subelement.
pub(crate) fn name(text: &str) -> Vec<u8> {
  element(DataType::Int8.code(), text.as_bytes())
}

/// An `miMATRIX` element holding `parts`, in order.
pub(crate) fn matrix(parts: &[Vec<u8>]) -> Vec<u8> {
  element(DataType::Matrix.code(), &parts.concat())
}

/// A `double` payload.
pub(crate) fn doubles(values: &[f64]) -> Vec<u8> {
  element(
    DataType::Double.code(),
    &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
  )
}

/// A little-endian file holding `elements`.
pub(crate) fn file(elements: &[Vec<u8>]) -> Vec<u8> {
  let mut bytes = header(ByteOrder::Little);

  for element in elements {
    bytes.extend_from_slice(element);
  }

  bytes
}

/// The class code of a `double` array.
pub(crate) const DOUBLE: u8 = 6;
/// The class code of a cell array.
pub(crate) const CELL: u8 = 1;
/// The class code of a struct array.
pub(crate) const STRUCT: u8 = 2;
/// The class code of a char array.
pub(crate) const CHAR: u8 = 4;

/// A `1x1` struct named `s` whose field-name subelements are `width` and `names`, with one empty field value.
pub(crate) fn record(width: Vec<u8>, names: Vec<u8>) -> Vec<u8> {
  matrix(&[
    flags(STRUCT, 0),
    dims(&[1, 1]),
    name("s"),
    width,
    names,
    element(DataType::Matrix.code(), &[]),
  ])
}

/// One `miINT32` value as a data element.
pub(crate) fn int32(value: i32) -> Vec<u8> {
  element(DataType::Int32.code(), &value.to_le_bytes())
}
