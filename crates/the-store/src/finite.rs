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

/// Fails if `value` holds a NaN or an infinity anywhere; writes nothing and allocates only for the error.
///
/// # Arguments
///
/// * `value` - any serialisable value: a `serde_json::Value`, a struct of parameters, a collection.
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
/// # Arguments
///
/// * `value` - the float met, widened to `f64` (an `f32` widens exactly, NaN and infinities included).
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
mod tests {
  use serde::{Serialize, Serializer};

  use super::check;

  #[test]
  fn finite_values_pass_and_non_finite_ones_fail_wherever_they_sit() {
    assert!(check(&serde_json::json!({ "lr": 0.1, "n": 3, "none": null })).is_ok());
    assert!(check(&f64::NAN).is_err());
    assert!(check(&vec![1.0_f32, f32::INFINITY]).is_err());
    assert!(check(&std::collections::BTreeMap::from([("t", Some(f64::NEG_INFINITY))])).is_err());
  }

  /// One payload of every shape serde's data model has, each holding the float `x`.
  #[derive(Serialize)]
  enum Shape {
    Unit,
    Newtype(f64),
    Tuple(u8, f64),
    Struct { x: f64 },
  }

  #[derive(Serialize)]
  struct Unit;

  #[derive(Serialize)]
  struct Newtype(f32);

  #[derive(Serialize)]
  struct Pair(i8, f64);

  /// Every non-float scalar serde knows, plus a float in a struct field.
  #[derive(Serialize)]
  struct Scalars {
    flag: bool,
    small: (i8, i16, i32, i64, i128),
    unsigned: (u8, u16, u32, u64, u128),
    letter: char,
    text: &'static str,
    nothing: Option<f64>,
    unit: (),
    unit_struct: Unit,
    x: f64,
  }

  /// A map whose only key is a float, and a byte string: shapes no derive above reaches.
  struct FloatKey(f64);

  impl Serialize for FloatKey {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
      use serde::ser::SerializeMap;

      let mut map = serializer.serialize_map(Some(1))?;
      map.serialize_key(&self.0)?;
      map.serialize_value(&0_u8)?;

      map.end()
    }
  }

  struct Bytes;

  impl Serialize for Bytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
      serializer.serialize_bytes(b"raw")
    }
  }

  fn scalars(x: f64) -> Scalars {
    Scalars {
      flag: true,
      small: (-1, -2, -3, -4, -5),
      unsigned: (1, 2, 3, 4, 5),
      letter: 'k',
      text: "text",
      nothing: None,
      unit: (),
      unit_struct: Unit,
      x,
    }
  }

  #[test]
  fn every_shape_of_the_data_model_passes_when_finite_and_fails_when_not() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
      for (name, finite, refused) in [
        (
          "newtype variant",
          check(&Shape::Newtype(1.5)),
          check(&Shape::Newtype(bad)),
        ),
        (
          "tuple variant",
          check(&Shape::Tuple(1, 1.5)),
          check(&Shape::Tuple(1, bad)),
        ),
        (
          "struct variant",
          check(&Shape::Struct { x: 1.5 }),
          check(&Shape::Struct { x: bad }),
        ),
        ("tuple struct", check(&Pair(1, 1.5)), check(&Pair(1, bad))),
        ("tuple", check(&(1_u8, 1.5_f64)), check(&(1_u8, bad))),
        ("struct field", check(&scalars(1.5)), check(&scalars(bad))),
        ("map key", check(&FloatKey(1.5)), check(&FloatKey(bad))),
        ("option", check(&Some(1.5_f64)), check(&Some(bad))),
      ] {
        assert!(finite.is_ok(), "{name}: a finite value was refused");
        assert!(refused.is_err(), "{name}: {bad} was accepted");
      }
    }

    assert!(check(&Newtype(f32::NAN)).is_err(), "an f32 NaN is caught too");
    assert!(check(&Newtype(1.0)).is_ok());
    assert!(check(&Shape::Unit).is_ok());
    assert!(check(&Unit).is_ok());
    assert!(check(&Bytes).is_ok());
  }

  #[test]
  fn the_refusal_names_the_value_and_why() {
    let Err(error) = check(&f64::NEG_INFINITY) else {
      panic!("-inf was accepted")
    };

    let text = error.to_string();
    assert!(text.starts_with("-inf is not a finite number"), "{text}");
    assert!(text.contains("null"), "{text}");
  }

  #[test]
  fn the_largest_finite_floats_are_accepted() {
    assert!(check(&[f64::MAX, f64::MIN, f64::MIN_POSITIVE, -0.0]).is_ok());
    assert!(check(&[f32::MAX, f32::MIN]).is_ok());
  }
}
