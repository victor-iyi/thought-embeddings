//! Unit tests of keys and recipes: the canonical form, the stable key encoding, and keys as text.

use serde_json::json;

use super::*;
use crate::testing::TestResult;

fn canonical_text(value: &serde_json::Value) -> String {
  let mut out = Vec::new();
  canonical(value, &mut out);

  String::from_utf8(out).unwrap_or_default()
}

fn recipe() -> Recipe {
  Recipe::new("test.kind", Producer::with_closure("test/key", "1", "closure"))
}

#[test]
fn the_canonical_form_sorts_keys_and_normalises_numbers() {
  let value = json!({ "b": [1, 2.5, -0.0, null, true], "a": { "y": "q\"uote", "x": false }, "Z": 1e300 });

  assert_eq!(
    canonical_text(&value),
    r#"{"Z":1e300,"a":{"x":false,"y":"q\"uote"},"b":[1,2.5,0,null,true]}"#,
    "keys sort bytewise, so upper case first"
  );

  // Integral floats below 2^53 become integers; at or above it they stay floats; u64 beyond i64 stays exact.
  assert_eq!(canonical_text(&json!(9_007_199_254_740_991.0)), "9007199254740991");
  assert_eq!(canonical_text(&json!(9_007_199_254_740_992.0)), "9007199254740992.0");
  assert_eq!(canonical_text(&json!(u64::MAX)), "18446744073709551615");
  assert_eq!(canonical_text(&json!(i64::MIN)), "-9223372036854775808");
  assert_eq!(canonical_text(&json!(0.1)), "0.1");
}

/// The canonical form as it was first written: a fresh `String` for every number, string and object name.
///
/// Kept as the reference [`canonical`] must agree with byte for byte, since those bytes are what every key hashes.
fn reference_form(value: &serde_json::Value, out: &mut Vec<u8>) {
  use serde_json::Value;

  match value {
    Value::Null => out.extend_from_slice(b"null"),
    Value::Bool(flag) => out.extend_from_slice(if *flag { b"true" } else { b"false" }),
    Value::Number(number) => {
      let text = if let Some(int) = number.as_i64() {
        int.to_string()
      } else if let Some(int) = number.as_u64() {
        int.to_string()
      } else {
        let float = number.as_f64().unwrap_or(f64::NAN);

        if float.fract() == 0.0 && float.abs() < EXACT_F64 {
          #[expect(clippy::cast_possible_truncation, reason = "integral and below 2^53")]
          let int = float as i64;

          int.to_string()
        } else {
          format!("{float:?}")
        }
      };

      out.extend_from_slice(text.as_bytes());
    }
    Value::String(text) => out.extend_from_slice(Value::String(text.clone()).to_string().as_bytes()),
    Value::Array(items) => {
      out.push(b'[');

      for (index, item) in items.iter().enumerate() {
        if index > 0 {
          out.push(b',');
        }

        reference_form(item, out);
      }

      out.push(b']');
    }
    Value::Object(map) => {
      let mut entries: Vec<(&String, &Value)> = map.iter().collect();
      entries.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
      out.push(b'{');

      for (index, (name, item)) in entries.into_iter().enumerate() {
        if index > 0 {
          out.push(b',');
        }

        out.extend_from_slice(Value::String(name.clone()).to_string().as_bytes());
        out.push(b':');
        reference_form(item, out);
      }

      out.push(b'}');
    }
  }
}

/// Any JSON value a recipe's parameters can hold: every kind of number, any text, nested lists and objects.
fn any_json() -> impl proptest::strategy::Strategy<Value = serde_json::Value> {
  use proptest::prelude::*;

  let leaf = prop_oneof![
    Just(serde_json::Value::Null),
    any::<bool>().prop_map(serde_json::Value::from),
    any::<i64>().prop_map(serde_json::Value::from),
    any::<u64>().prop_map(serde_json::Value::from),
    any::<f64>()
      .prop_filter("JSON has no NaN or infinity", |float| float.is_finite())
      .prop_map(serde_json::Value::from),
    any::<i32>().prop_map(|whole| serde_json::Value::from(f64::from(whole))),
    any::<String>().prop_map(serde_json::Value::from),
  ];

  leaf.prop_recursive(4, 64, 8, |inner| {
    prop_oneof![
      proptest::collection::vec(inner.clone(), 0..8).prop_map(serde_json::Value::from),
      proptest::collection::btree_map(any::<String>(), inner, 0..8)
        .prop_map(|entries| serde_json::Value::Object(entries.into_iter().collect())),
    ]
  })
}

proptest::proptest! {
  #[test]
  fn the_canonical_form_written_in_place_is_the_reference_form_byte_for_byte(value in any_json()) {
    let (mut written, mut reference) = (Vec::new(), Vec::new());

    canonical(&value, &mut written);
    reference_form(&value, &mut reference);

    proptest::prop_assert_eq!(written, reference);
  }
}

#[test]
fn text_that_needs_escaping_is_written_as_the_reference_form_writes_it() {
  // Quotes, a backslash, control characters, a line break, text outside ASCII and outside the basic plane.
  let awkward = json!({ "q\"\\\u{1}\n\u{7f}": ["tab\there", "é", "日本", "\u{1f600}", ""], "": 1.5e-7 });
  let (mut written, mut reference) = (Vec::new(), Vec::new());

  canonical(&awkward, &mut written);
  reference_form(&awkward, &mut reference);

  assert_eq!(written, reference);
}

// The bytes a key is made of are an on-disk format: every artifact in every store is named by them. This pins one
// recipe's key, so a change to the encoding, the context string or the canonical form cannot pass unnoticed.
#[test]
fn the_key_encoding_is_stable() -> TestResult {
  let key = recipe()
    .input(Key::from_bytes([1; 32]))
    .params(&json!({ "window": 350.0, "tasks": ["SR", "NR"], "lr": 0.001 }))?
    .key();

  assert_eq!(key.to_hex(), GOLDEN);

  Ok(())
}

/// The key of the recipe in [`the_key_encoding_is_stable`], computed once and written down.
const GOLDEN: &str = "ee2b94480f413fff8bfaa54d71f1081855c6c5596fc126e593a5dbe87f4e6c28";

#[test]
fn every_part_of_a_recipe_is_in_its_key() -> TestResult {
  let base = recipe().params(&json!({ "n": 1 }))?;

  let variants = [
    Recipe {
      kind: "test.other".into(),
      ..base.clone()
    },
    Recipe {
      producer: Producer::with_closure("test/other", "1", "closure"),
      ..base.clone()
    },
    Recipe {
      producer: Producer::with_closure("test/key", "2", "closure"),
      ..base.clone()
    },
    Recipe {
      producer: Producer::with_closure("test/key", "1", "other"),
      ..base.clone()
    },
    base.clone().params(&json!({ "n": 2 }))?,
    base.clone().input(Key::from_bytes([0; 32])),
  ];

  for (index, variant) in variants.iter().enumerate() {
    assert_ne!(variant.key(), base.key(), "variant {index}");
  }

  Ok(())
}

#[test]
fn input_order_matters_and_fields_cannot_bleed_into_each_other() {
  let (one, two) = (Key::from_bytes([1; 32]), Key::from_bytes([2; 32]));

  assert_ne!(
    recipe().input(one).input(two).key(),
    recipe().input(two).input(one).key()
  );

  // Without length prefixes these two would hash the same concatenation.
  let a = Recipe::new("ab", Producer::with_closure("c", "1", "x"));
  let b = Recipe::new("a", Producer::with_closure("bc", "1", "x"));

  assert_ne!(a.key(), b.key());
}

#[test]
fn a_key_round_trips_through_text_and_serde_and_rejects_bad_hex() -> TestResult {
  let key = Key::from(blake3::hash(b"round trip"));
  let json = serde_json::to_string(&key)?;

  assert_eq!(json, format!("\"{key}\""));
  assert_eq!(serde_json::from_str::<Key>(&json)?, key);
  assert_eq!(String::from(key), key.to_hex());
  assert_eq!(Key::try_from(key.to_hex())?, key);

  for bad in ["", "zz", &key.to_hex()[..63], &format!("{key}0")] {
    assert!(
      matches!(bad.parse::<Key>(), Err(StoreError::InvalidKey(text)) if text == bad),
      "{bad:?}"
    );
  }

  assert!(serde_json::from_str::<Key>("\"nope\"").is_err());
  assert_eq!(format!("{key:?}"), format!("Key({})", &key.to_hex()[..16]));
  assert_eq!(key.shard(), key.to_hex()[..2]);

  Ok(())
}

#[test]
fn a_key_is_one_json_string_wherever_serde_meets_it() -> TestResult {
  let key = Key::from(blake3::hash(b"serde"));
  let hex = key.to_hex();

  // Borrowed text, an owned value, and the key of a map: the three ways a deserializer hands a string over.
  assert_eq!(serde_json::from_str::<Key>(&format!("\"{hex}\""))?, key);
  assert_eq!(serde_json::from_value::<Key>(json!(hex))?, key);
  assert_eq!(serde_json::to_value(key)?, json!(hex));

  let by_key = std::collections::BTreeMap::from([(key, 7_u8)]);
  let text = serde_json::to_string(&by_key)?;

  assert_eq!(text, format!("{{\"{hex}\":7}}"));

  assert_eq!(
    serde_json::from_str::<std::collections::BTreeMap<Key, u8>>(&text)?,
    by_key
  );

  // What is refused says why, in the words a bad key always got.
  let bad_text = serde_json::from_str::<Key>("\"nope\"")
    .map(|_| ())
    .map_err(|error| error.to_string());

  assert!(
    bad_text
      .as_ref()
      .is_err_and(|error| error.starts_with(r#""nope" is not a valid key"#)),
    "{bad_text:?}"
  );

  let not_text = serde_json::from_str::<Key>("7")
    .map(|_| ())
    .map_err(|error| error.to_string());

  assert!(
    not_text
      .as_ref()
      .is_err_and(|error| error.contains("expected a key: 64 hex characters")),
    "{not_text:?}"
  );

  Ok(())
}

#[test]
fn inputs_added_together_are_the_inputs_added_one_by_one() {
  let keys = [
    Key::from_bytes([1; 32]),
    Key::from_bytes([2; 32]),
    Key::from_bytes([3; 32]),
  ];

  let together = recipe().input(keys[0]).inputs(keys[1..].iter().copied());

  assert_eq!(
    together.inputs, keys,
    "after the ones already there, in the order given"
  );

  assert_eq!(
    together.key(),
    recipe().input(keys[0]).input(keys[1]).input(keys[2]).key()
  );

  assert_eq!(recipe().inputs([]).key(), recipe().key(), "no inputs change nothing");
}

#[test]
fn keys_order_as_their_hex_does() {
  let mut keys: Vec<Key> = (0_u8..20).map(|i| Key::from(blake3::hash(&[i]))).collect();
  keys.sort();

  let hex: Vec<String> = keys.iter().map(Key::to_hex).collect();
  let mut sorted = hex.clone();
  sorted.sort();

  assert_eq!(hex, sorted);
}

#[test]
fn the_shard_is_the_first_two_hex_characters_for_every_first_byte() {
  for first in 0..=u8::MAX {
    let mut bytes = [0x5a_u8; 32];
    bytes[0] = first;

    let key = Key::from_bytes(bytes);

    assert_eq!(key.shard(), key.to_hex()[..2], "first byte {first:#04x}");
    assert_eq!(*key.hex(), key.to_hex(), "the borrowed form is the same text");
    assert_eq!(key.to_string(), key.to_hex());
  }
}
