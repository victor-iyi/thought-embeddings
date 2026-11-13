//! A serializer that writes nothing and fails on the first non-finite float, so recipe parameters never hash NaN as
//! `null`.
//!
//! `serde_json` turns NaN and both infinities into `null`, which would give a recipe holding one the key of a recipe
//! holding `null`. [`check`] walks any [`Serialize`] value through [`Finite`], which visits every float wherever it
//! sits (a field, an option, a sequence element, a map key or value, an enum payload) and refuses the first one that
//! is not finite; [`Recipe::params`](crate::Recipe::params) calls it before converting.

use serde::ser::{self, Error as _, Serialize};

/// The error [`check`] returns: `serde_json`'s, so it fits [`StoreError::Params`](crate::StoreError::Params).
type Error = serde_json::Error;

/// Fails if `value` holds a NaN or an infinity anywhere.
///
/// `value` is anything serialisable: a `serde_json::Value`, a struct of parameters, a collection. The check writes
/// nothing, formats nothing and allocates only for the error.
///
/// # Errors
///
/// A [`serde_json::Error`] naming the first non-finite float met, or any error `value`'s own [`Serialize`] raises.
pub(crate) fn check(value: &impl Serialize) -> Result<(), Error> {
  value.serialize(Finite)
}

/// A [`ser::Serializer`] that produces nothing and checks every float it is shown with [`float`].
struct Finite;

/// `Ok` for a finite float; an error saying why NaN and infinities are refused otherwise.
///
/// An `f32` is widened to `f64` first, which is exact, NaN and infinities included.
fn float(value: f64) -> Result<(), Error> {
  if value.is_finite() {
    Ok(())
  } else {
    Err(Error::custom(format!(
      "{value} is not a finite number; NaN and infinities cannot be told from null once serialised"
    )))
  }
}

impl ser::Serializer for Finite {
  type Ok = ();
  type Error = Error;
  type SerializeSeq = Self;
  type SerializeTuple = Self;
  type SerializeTupleStruct = Self;
  type SerializeTupleVariant = Self;
  type SerializeMap = Self;
  type SerializeStruct = Self;
  type SerializeStructVariant = Self;

  fn serialize_bool(self, _: bool) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_i8(self, _: i8) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_i16(self, _: i16) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_i32(self, _: i32) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_i64(self, _: i64) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_i128(self, _: i128) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_u8(self, _: u8) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_u16(self, _: u16) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_u32(self, _: u32) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_u64(self, _: u64) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_u128(self, _: u128) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_f32(self, value: f32) -> Result<(), Error> {
    float(f64::from(value))
  }

  fn serialize_f64(self, value: f64) -> Result<(), Error> {
    float(value)
  }

  fn serialize_char(self, _: char) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_str(self, _: &str) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_bytes(self, _: &[u8]) -> Result<(), Error> {
    Ok(())
  }

  // The default formats the value into a new `String` only to look at nothing in it.
  fn collect_str<T: ?Sized + std::fmt::Display>(self, _: &T) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_none(self) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_some<T: ?Sized + Serialize>(self, value: &T) -> Result<(), Error> {
    value.serialize(self)
  }

  fn serialize_unit(self) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_unit_struct(self, _: &'static str) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_unit_variant(self, _: &'static str, _: u32, _: &'static str) -> Result<(), Error> {
    Ok(())
  }

  fn serialize_newtype_struct<T: ?Sized + Serialize>(self, _: &'static str, value: &T) -> Result<(), Error> {
    value.serialize(self)
  }

  fn serialize_newtype_variant<T: ?Sized + Serialize>(
    self,
    _: &'static str,
    _: u32,
    _: &'static str,
    value: &T,
  ) -> Result<(), Error> {
    value.serialize(self)
  }

  fn serialize_seq(self, _: Option<usize>) -> Result<Self, Error> {
    Ok(self)
  }

  fn serialize_tuple(self, _: usize) -> Result<Self, Error> {
    Ok(self)
  }

  fn serialize_tuple_struct(self, _: &'static str, _: usize) -> Result<Self, Error> {
    Ok(self)
  }

  fn serialize_tuple_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> Result<Self, Error> {
    Ok(self)
  }

  fn serialize_map(self, _: Option<usize>) -> Result<Self, Error> {
    Ok(self)
  }

  fn serialize_struct(self, _: &'static str, _: usize) -> Result<Self, Error> {
    Ok(self)
  }

  fn serialize_struct_variant(self, _: &'static str, _: u32, _: &'static str, _: usize) -> Result<Self, Error> {
    Ok(self)
  }
}

impl ser::SerializeSeq for Finite {
  type Ok = ();
  type Error = Error;

  fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
    value.serialize(Finite)
  }

  fn end(self) -> Result<(), Error> {
    Ok(())
  }
}

impl ser::SerializeTuple for Finite {
  type Ok = ();
  type Error = Error;

  fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
    value.serialize(Finite)
  }

  fn end(self) -> Result<(), Error> {
    Ok(())
  }
}

impl ser::SerializeTupleStruct for Finite {
  type Ok = ();
  type Error = Error;

  fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
    value.serialize(Finite)
  }

  fn end(self) -> Result<(), Error> {
    Ok(())
  }
}

impl ser::SerializeTupleVariant for Finite {
  type Ok = ();
  type Error = Error;

  fn serialize_field<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
    value.serialize(Finite)
  }

  fn end(self) -> Result<(), Error> {
    Ok(())
  }
}

impl ser::SerializeMap for Finite {
  type Ok = ();
  type Error = Error;

  fn serialize_key<T: ?Sized + Serialize>(&mut self, key: &T) -> Result<(), Error> {
    key.serialize(Finite)
  }

  fn serialize_value<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Error> {
    value.serialize(Finite)
  }

  fn end(self) -> Result<(), Error> {
    Ok(())
  }
}

impl ser::SerializeStruct for Finite {
  type Ok = ();
  type Error = Error;

  fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &'static str, value: &T) -> Result<(), Error> {
    value.serialize(Finite)
  }

  fn end(self) -> Result<(), Error> {
    Ok(())
  }
}

impl ser::SerializeStructVariant for Finite {
  type Ok = ();
  type Error = Error;

  fn serialize_field<T: ?Sized + Serialize>(&mut self, _: &'static str, value: &T) -> Result<(), Error> {
    value.serialize(Finite)
  }

  fn end(self) -> Result<(), Error> {
    Ok(())
  }
}

#[cfg(test)]
mod tests;
