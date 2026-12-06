//! The serializer for map keys, which writes one as text the way `serde_json` does.
//!
//! # Examples
//!
//! Shown in use by `tests/package/test_convert.py::test_every_dict_has_string_keys_in_sorted_order`.

use serde::Serialize;
use serde::ser::{Impossible, Serializer};

use super::error::ConvertError;

/// The message `serde_json` gives a map key that is not text or a number.
const KEY_MUST_BE_A_STRING: &str = "key must be a string";

/// The message `serde_json` gives a float key that is NaN or infinite.
const FLOAT_KEY_MUST_BE_FINITE: &str = "float key must be finite (got NaN or +/-inf)";

/// A map key as text, the way `serde_json` writes one: text as it is, a number or `bool` as its digits or word.
pub(super) struct MapKey;

/// The `Serializer` methods that write a key as its `Display` text.
macro_rules! key_as_text {
  ($($method:ident($type:ty)),* $(,)?) => {
    $(
      fn $method(self, value: $type) -> Result<String, ConvertError> {
        Ok(value.to_string())
      }
    )*
  };
}

/// The `Serializer` methods that refuse a key, whatever it holds.
macro_rules! key_refused {
  ($($method:ident($($argument:ident: $type:ty),*) -> $output:ty),* $(,)?) => {
    $(
      fn $method(self, $($argument: $type),*) -> Result<$output, ConvertError> {
        Err(not_a_string())
      }
    )*
  };
}

impl Serializer for MapKey {
  type Ok = String;
  type Error = ConvertError;
  type SerializeSeq = Impossible<String, ConvertError>;
  type SerializeTuple = Impossible<String, ConvertError>;
  type SerializeTupleStruct = Impossible<String, ConvertError>;
  type SerializeTupleVariant = Impossible<String, ConvertError>;
  type SerializeMap = Impossible<String, ConvertError>;
  type SerializeStruct = Impossible<String, ConvertError>;
  type SerializeStructVariant = Impossible<String, ConvertError>;

  key_as_text! {
    serialize_i8(i8), serialize_i16(i16), serialize_i32(i32), serialize_i64(i64), serialize_i128(i128),
    serialize_u8(u8), serialize_u16(u16), serialize_u32(u32), serialize_u64(u64), serialize_u128(u128),
    serialize_char(char), serialize_str(&str),
  }

  key_refused! {
    serialize_bytes(_value: &[u8]) -> String,
    serialize_none() -> String,
    serialize_unit() -> String,
    serialize_unit_struct(_name: &'static str) -> String,
    serialize_seq(_len: Option<usize>) -> Self::SerializeSeq,
    serialize_tuple(_len: usize) -> Self::SerializeTuple,
    serialize_tuple_struct(_name: &'static str, _len: usize) -> Self::SerializeTupleStruct,
    serialize_tuple_variant(_name: &'static str, _index: u32, _variant: &'static str, _len: usize)
      -> Self::SerializeTupleVariant,
    serialize_map(_len: Option<usize>) -> Self::SerializeMap,
    serialize_struct(_name: &'static str, _len: usize) -> Self::SerializeStruct,
    serialize_struct_variant(_name: &'static str, _index: u32, _variant: &'static str, _len: usize)
      -> Self::SerializeStructVariant,
  }

  fn serialize_bool(self, value: bool) -> Result<String, ConvertError> {
    Ok(if value { "true" } else { "false" }.to_owned())
  }

  fn serialize_f32(self, value: f32) -> Result<String, ConvertError> {
    float_key(&value, value.is_finite())
  }

  fn serialize_f64(self, value: f64) -> Result<String, ConvertError> {
    float_key(&value, value.is_finite())
  }

  fn serialize_some<T>(self, _value: &T) -> Result<String, ConvertError>
  where
    T: ?Sized + Serialize,
  {
    Err(not_a_string())
  }

  fn serialize_unit_variant(
    self,
    _name: &'static str,
    _index: u32,
    variant: &'static str,
  ) -> Result<String, ConvertError> {
    Ok(variant.to_owned())
  }

  fn serialize_newtype_struct<T>(self, _name: &'static str, value: &T) -> Result<String, ConvertError>
  where
    T: ?Sized + Serialize,
  {
    value.serialize(self)
  }

  fn serialize_newtype_variant<T>(
    self,
    _name: &'static str,
    _index: u32,
    _variant: &'static str,
    _value: &T,
  ) -> Result<String, ConvertError>
  where
    T: ?Sized + Serialize,
  {
    Err(not_a_string())
  }
}

/// The refusal of a key that is not text or a number.
fn not_a_string() -> ConvertError {
  ConvertError::Serde(KEY_MUST_BE_A_STRING.to_owned())
}

/// A float as the text `serde_json` writes it; NaN and infinity cannot be a key.
fn float_key<F: Serialize>(value: &F, finite: bool) -> Result<String, ConvertError> {
  if finite {
    serde_json::to_string(value).map_err(|error| ConvertError::Serde(error.to_string()))
  } else {
    Err(ConvertError::Serde(FLOAT_KEY_MUST_BE_FINITE.to_owned()))
  }
}
