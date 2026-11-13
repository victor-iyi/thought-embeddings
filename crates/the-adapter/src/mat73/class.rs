//! The `MATLAB_class` attribute: the class of the value an object holds.

use super::CANONICAL_EMPTY;
use crate::hdf5::{Attribute, Object};
use crate::mat::NumericClass;

/// A `MATLAB_class`, as this reader tells classes apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Class {
  /// `struct`.
  Struct,
  /// `cell`.
  Cell,
  /// `char`.
  Char,
  /// `logical`.
  Logical,
  /// A numeric class (`double` .. `uint64`).
  Numeric(NumericClass),
  /// [`CANONICAL_EMPTY`].
  CanonicalEmpty,
  /// Any other class (`function_handle`, an object's class name, ...), refused where it is decoded.
  Other,
}

impl Class {
  /// The class named `name` (the attribute's bytes, trailing NULs and spaces removed).
  fn from_name(name: &[u8]) -> Self {
    match name {
      b"struct" => Self::Struct,
      b"cell" => Self::Cell,
      b"char" => Self::Char,
      b"logical" => Self::Logical,
      b"double" => Self::Numeric(NumericClass::Double),
      b"single" => Self::Numeric(NumericClass::Single),
      b"int8" => Self::Numeric(NumericClass::Int8),
      b"uint8" => Self::Numeric(NumericClass::UInt8),
      b"int16" => Self::Numeric(NumericClass::Int16),
      b"uint16" => Self::Numeric(NumericClass::UInt16),
      b"int32" => Self::Numeric(NumericClass::Int32),
      b"uint32" => Self::Numeric(NumericClass::UInt32),
      b"int64" => Self::Numeric(NumericClass::Int64),
      b"uint64" => Self::Numeric(NumericClass::UInt64),
      name if name == CANONICAL_EMPTY.as_bytes() => Self::CanonicalEmpty,
      _ => Self::Other,
    }
  }
}

/// The bytes of an object's `MATLAB_class`, if it has one (a string attribute).
pub(super) fn class_bytes(object: &Object) -> Option<&[u8]> {
  object.attribute("MATLAB_class").and_then(Attribute::text_bytes)
}

/// The `MATLAB_class` of an object, if it has one, without allocating.
pub(super) fn class(object: &Object) -> Option<Class> {
  class_bytes(object).map(Class::from_name)
}

/// The `MATLAB_class` of an object as text, for an error message.
pub(super) fn class_name(object: &Object) -> String {
  object
    .attribute("MATLAB_class")
    .and_then(Attribute::text)
    .unwrap_or_default()
}
