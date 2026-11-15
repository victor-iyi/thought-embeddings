//! Unit tests of the finite-float check, over every shape of serde's data model.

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

/// A value serialised through `collect_str`, as paths and dates are, that counts how often it is formatted.
struct Formatted<'a>(&'a std::cell::Cell<usize>);

impl std::fmt::Display for Formatted<'_> {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    self.0.set(self.0.get() + 1);

    f.write_str("formatted")
  }
}

impl Serialize for Formatted<'_> {
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(self)
  }
}

#[test]
fn a_value_serialised_as_its_display_text_is_never_formatted() {
  let formatted = std::cell::Cell::new(0);

  assert!(check(&[Formatted(&formatted), Formatted(&formatted)]).is_ok());

  assert_eq!(
    formatted.get(),
    0,
    "the check looks at floats only, so it builds no text"
  );
}
