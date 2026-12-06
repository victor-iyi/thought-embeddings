//! The serde serializer that builds Python objects as a value serialises.
//!
//! # Examples
//!
//! Shown in use by `tests/package/test_convert.py::test_a_large_unsigned_id_stays_an_exact_int`.

use pyo3::BoundObject as _;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use serde::Serialize;
use serde::ser::Serializer;

use super::compound::{Entries, Fields, Items, VariantItems};
use super::error::ConvertError;

// A `RawValue` reaches a serializer as a struct and a field of this name: it must equal `serde_json`'s private token.
/// The name `serde_json` gives the struct (and its field) that a raw JSON value serialises as.
pub(super) const RAW_VALUE_TOKEN: &str = "$serde_json::private::RawValue";

/// A serde serializer whose output is the Python object.
#[derive(Clone, Copy)]
pub(super) struct ToPython<'py> {
  /// The interpreter the objects belong to.
  pub(super) py: Python<'py>,
}

impl<'py> ToPython<'py> {
  /// Any value PyO3 can convert, as an object.
  pub(super) fn object<T>(self, value: T) -> Result<Bound<'py, PyAny>, ConvertError>
  where
    T: IntoPyObject<'py>,
    T::Error: Into<PyErr>,
  {
    match value.into_pyobject(self.py) {
      Ok(object) => Ok(object.into_bound().into_any()),
      Err(error) => Err(ConvertError::Python(error.into())),
    }
  }

  /// `None`.
  pub(super) fn none(self) -> Bound<'py, PyAny> {
    self.py.None().into_bound(self.py)
  }

  /// `{variant: inner}`.
  pub(super) fn tagged(
    self,
    variant: &'static str,
    inner: Bound<'py, PyAny>,
  ) -> Result<Bound<'py, PyAny>, ConvertError> {
    let dict = PyDict::new(self.py);

    dict.set_item(PyString::intern(self.py, variant), inner)?;

    Ok(dict.into_any())
  }
}

impl<'py> Serializer for ToPython<'py> {
  type Ok = Bound<'py, PyAny>;
  type Error = ConvertError;
  type SerializeSeq = Items<'py>;
  type SerializeTuple = Items<'py>;
  type SerializeTupleStruct = Items<'py>;
  type SerializeTupleVariant = VariantItems<'py>;
  type SerializeMap = Entries<'py>;
  type SerializeStruct = Fields<'py>;
  type SerializeStructVariant = Entries<'py>;

  fn serialize_bool(self, value: bool) -> Result<Self::Ok, Self::Error> {
    self.object(value)
  }

  fn serialize_i8(self, value: i8) -> Result<Self::Ok, Self::Error> {
    self.object(i64::from(value))
  }

  fn serialize_i16(self, value: i16) -> Result<Self::Ok, Self::Error> {
    self.object(i64::from(value))
  }

  fn serialize_i32(self, value: i32) -> Result<Self::Ok, Self::Error> {
    self.object(i64::from(value))
  }

  fn serialize_i64(self, value: i64) -> Result<Self::Ok, Self::Error> {
    self.object(value)
  }

  fn serialize_i128(self, value: i128) -> Result<Self::Ok, Self::Error> {
    if let Ok(value) = u64::try_from(value) {
      self.object(value)
    } else if let Ok(value) = i64::try_from(value) {
      self.object(value)
    } else {
      Err(ConvertError::Serde(NUMBER_OUT_OF_RANGE.to_owned()))
    }
  }

  fn serialize_u8(self, value: u8) -> Result<Self::Ok, Self::Error> {
    self.object(u64::from(value))
  }

  fn serialize_u16(self, value: u16) -> Result<Self::Ok, Self::Error> {
    self.object(u64::from(value))
  }

  fn serialize_u32(self, value: u32) -> Result<Self::Ok, Self::Error> {
    self.object(u64::from(value))
  }

  fn serialize_u64(self, value: u64) -> Result<Self::Ok, Self::Error> {
    self.object(value)
  }

  fn serialize_u128(self, value: u128) -> Result<Self::Ok, Self::Error> {
    match u64::try_from(value) {
      Ok(value) => self.object(value),
      Err(_) => Err(ConvertError::Serde(NUMBER_OUT_OF_RANGE.to_owned())),
    }
  }

  fn serialize_f32(self, value: f32) -> Result<Self::Ok, Self::Error> {
    self.serialize_f64(f64::from(value))
  }

  fn serialize_f64(self, value: f64) -> Result<Self::Ok, Self::Error> {
    // JSON has no spelling for NaN or infinity, so neither has the record.
    if value.is_finite() {
      self.object(value)
    } else {
      Ok(self.none())
    }
  }

  fn serialize_char(self, value: char) -> Result<Self::Ok, Self::Error> {
    let mut buffer = [0_u8; 4];

    self.object(&*value.encode_utf8(&mut buffer))
  }

  fn serialize_str(self, value: &str) -> Result<Self::Ok, Self::Error> {
    self.object(value)
  }

  fn serialize_bytes(self, value: &[u8]) -> Result<Self::Ok, Self::Error> {
    Ok(PyList::new(self.py, value.iter().copied())?.into_any())
  }

  fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
    Ok(self.none())
  }

  fn serialize_some<T>(self, value: &T) -> Result<Self::Ok, Self::Error>
  where
    T: ?Sized + Serialize,
  {
    value.serialize(self)
  }

  fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
    Ok(self.none())
  }

  fn serialize_unit_struct(self, _name: &'static str) -> Result<Self::Ok, Self::Error> {
    Ok(self.none())
  }

  fn serialize_unit_variant(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
  ) -> Result<Self::Ok, Self::Error> {
    self.object(variant)
  }

  fn serialize_newtype_struct<T>(self, _name: &'static str, value: &T) -> Result<Self::Ok, Self::Error>
  where
    T: ?Sized + Serialize,
  {
    value.serialize(self)
  }

  fn serialize_newtype_variant<T>(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
    value: &T,
  ) -> Result<Self::Ok, Self::Error>
  where
    T: ?Sized + Serialize,
  {
    self.tagged(variant, value.serialize(self)?)
  }

  fn serialize_seq(self, len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
    Ok(Items::new(self, len.unwrap_or(0)))
  }

  fn serialize_tuple(self, len: usize) -> Result<Self::SerializeTuple, Self::Error> {
    Ok(Items::new(self, len))
  }

  fn serialize_tuple_struct(self, _name: &'static str, len: usize) -> Result<Self::SerializeTupleStruct, Self::Error> {
    Ok(Items::new(self, len))
  }

  fn serialize_tuple_variant(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
    len: usize,
  ) -> Result<Self::SerializeTupleVariant, Self::Error> {
    Ok(VariantItems {
      variant,
      items: Items::new(self, len),
    })
  }

  fn serialize_map(self, len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
    Ok(Entries::new(self, len.unwrap_or(0), None))
  }

  fn serialize_struct(self, name: &'static str, len: usize) -> Result<Self::SerializeStruct, Self::Error> {
    if name == RAW_VALUE_TOKEN {
      Ok(Fields::Raw { to: self, parsed: None })
    } else {
      Ok(Fields::Entries(Entries::new(self, len, None)))
    }
  }

  fn serialize_struct_variant(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
    len: usize,
  ) -> Result<Self::SerializeStructVariant, Self::Error> {
    Ok(Entries::new(self, len, Some(variant)))
  }
}

/// The message `serde_json` gives an integer wider than 64 bits.
const NUMBER_OUT_OF_RANGE: &str = "number out of range";
