//! Content keys: a BLAKE3 digest of what produced an artifact.
//!
//! A [`Recipe`] names a computation (its kind, inputs, parameters and producer); [`Recipe::key`] hashes it into a
//! [`Key`], the name the artifact is stored under. Two recipes with the same key are the same computation, so the
//! store runs it once.
//!
//! ```
//! use the_store::{Producer, Recipe};
//!
//! # fn main() -> Result<(), the_store::StoreError> {
//! let producer = Producer::with_closure("doc/views", "1", "closure");
//! let a = Recipe::new("views.epochs", producer.clone()).params(&serde_json::json!({ "window": 350, "step": 50 }))?;
//! let b = Recipe::new("views.epochs", producer).params(&serde_json::json!({ "step": 50, "window": 350.0 }))?;
//! assert_eq!(a.key(), b.key(), "key order and 350 vs 350.0 do not matter");
//! assert_ne!(a.key(), a.clone().input(b.key()).key(), "inputs do");
//! # Ok(())
//! # }
//! ```

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::StoreError;
use crate::finite;
use crate::producer::Producer;

/// Domain-separation context for artifact keys (BLAKE3's derive-key mode). Changing it invalidates every key ever
/// made.
const KEY_CONTEXT: &str = "thought-embeddings 2026-11 artifact key v1";

/// A 256-bit content key, written as 64 lowercase hex characters.
///
/// Used both for an artifact's identity (a [`Recipe::key`]) and for content hashes (a file's BLAKE3 in a
/// [`FileEntry`](crate::FileEntry), a manifest's output hash). It serialises as its hex string, and orders bytewise,
/// which is also the order of its hex form.
///
/// # Examples
///
/// ```
/// use the_store::Key;
///
/// # fn main() -> Result<(), the_store::StoreError> {
/// let key = Key::from(blake3::hash(b"bytes"));
/// let text = key.to_hex();
/// assert_eq!(text.len(), 64);
/// assert_eq!(text.parse::<Key>()?, key);
/// assert_eq!(key.shard(), text[..2]);
/// assert!("not hex".parse::<Key>().is_err());
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Key(
  /// The 32 digest bytes.
  [u8; 32],
);

impl Key {
  /// Wraps raw digest bytes, unchecked: any 32 bytes are a key.
  ///
  /// # Arguments
  ///
  /// * `bytes` - the digest, in the byte order BLAKE3 outputs it.
  ///
  /// # Examples
  ///
  /// ```
  /// let key = the_store::Key::from_bytes([0xab; 32]);
  /// assert_eq!(key.as_bytes(), &[0xab; 32]);
  /// assert!(key.to_hex().starts_with("abab"));
  /// ```
  #[must_use]
  pub const fn from_bytes(bytes: [u8; 32]) -> Self {
    Self(bytes)
  }

  /// The raw digest bytes.
  #[must_use]
  pub const fn as_bytes(&self) -> &[u8; 32] {
    &self.0
  }

  /// The key as 64 lowercase hex characters.
  #[must_use]
  pub fn to_hex(&self) -> String {
    blake3::Hash::from_bytes(self.0).to_hex().to_string()
  }

  /// The first two hex characters: the subdirectory of `objects/` the artifact lives in, so no directory holds more
  /// than about 1/256 of the store.
  #[must_use]
  pub fn shard(&self) -> String {
    self.to_hex()[..2].to_owned()
  }
}

impl From<blake3::Hash> for Key {
  fn from(hash: blake3::Hash) -> Self {
    Self(*hash.as_bytes())
  }
}

impl FromStr for Key {
  type Err = StoreError;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    blake3::Hash::from_hex(text)
      .map(Self::from)
      .map_err(|_| StoreError::InvalidKey(text.to_owned()))
  }
}

impl TryFrom<String> for Key {
  type Error = StoreError;

  fn try_from(text: String) -> Result<Self, Self::Error> {
    text.parse()
  }
}

impl From<Key> for String {
  fn from(key: Key) -> Self {
    key.to_hex()
  }
}

impl fmt::Display for Key {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(&self.to_hex())
  }
}

impl fmt::Debug for Key {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "Key({})", &self.to_hex()[..16])
  }
}

// Parameters are hashed as canonical JSON (object keys sorted), so the order a caller builds them in never changes the
// key; input order is semantic and is kept.
/// Everything that determines an artifact: its kind, its inputs, its parameters and its producer. Two recipes with
/// the same key are the same computation.
///
/// Build one with [`Recipe::new`], then [`Recipe::input`] and [`Recipe::params`]; the manifest stores it whole, so
/// an artifact always records how it was made.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
  /// What the artifact is, for example `ingest.l2.raw_samples` or `train.run`.
  pub kind: String,
  /// Keys (or group hashes) of what this one is computed from, in the order the producer reads them.
  pub inputs: Vec<Key>,
  /// Parameters that change the output, as canonical JSON.
  pub params: serde_json::Value,
  /// The code that produces the artifact.
  pub producer: Producer,
}

impl Recipe {
  /// Starts a recipe with no inputs and `null` parameters.
  ///
  /// # Arguments
  ///
  /// * `kind` - what the artifact is, a dotted name such as `ingest.l2.raw_samples`; part of the key.
  /// * `producer` - the code that makes it, usually [`producer!`](crate::producer!); part of the key.
  ///
  /// # Examples
  ///
  /// ```
  /// let recipe = the_store::Recipe::new("demo.kind", the_store::producer!("doc/new", 1));
  /// assert!(recipe.inputs.is_empty() && recipe.params.is_null());
  /// ```
  #[must_use]
  pub fn new(kind: impl Into<String>, producer: Producer) -> Self {
    Self {
      kind: kind.into(),
      inputs: Vec::new(),
      params: serde_json::Value::Null,
      producer,
    }
  }

  /// Adds an input: an artifact's key, or a [`Manifest::group_hash`](crate::Manifest::group_hash) over the part of an
  /// artifact this recipe reads (early cutoff: unchanged bytes there re-key nothing here).
  ///
  /// Inputs are kept in the order added, and the order is part of the key. Garbage collection follows an input that
  /// is an artifact key to keep that artifact alive; a group hash names no artifact, so pin the source too.
  ///
  /// # Arguments
  ///
  /// * `key` - the input's key or group hash.
  #[must_use]
  pub fn input(mut self, key: Key) -> Self {
    self.inputs.push(key);
    self
  }

  // The canonical form sorts object keys bytewise (whatever map type serde uses) and writes an integral float as the
  // integer it equals, so `350` and `350.0` (from Python or Rust) give one key. `serde_json` would turn NaN and
  // infinities into `null`, which would give them `null`'s key, so they are refused first.
  /// Sets the parameters from any serialisable value; a NaN or infinity anywhere in it is refused.
  ///
  /// Replaces any parameters set before. The key sees them in canonical form: object keys sorted bytewise, and a
  /// float equal to an integer below 2^53 written as that integer.
  ///
  /// # Arguments
  ///
  /// * `params` - everything that changes the output and is not an input: a `serde_json::Value`, or a struct.
  ///
  /// # Errors
  ///
  /// [`StoreError::Params`] if `params` holds a NaN or an infinity, or cannot be serialised.
  ///
  /// # Examples
  ///
  /// ```
  /// let recipe = the_store::Recipe::new("demo.kind", the_store::producer!("doc/params", 1));
  /// assert!(recipe.clone().params(&serde_json::json!({ "lr": 1e-3 })).is_ok());
  /// assert!(matches!(recipe.params(&f64::NAN), Err(the_store::StoreError::Params { .. })));
  /// ```
  pub fn params(mut self, params: &impl Serialize) -> Result<Self, StoreError> {
    finite::check(params).map_err(|source| StoreError::Params { source })?;
    self.params = serde_json::to_value(params).map_err(|source| StoreError::Params { source })?;

    Ok(self)
  }

  /// The content key of this recipe: BLAKE3 in derive-key mode over the kind, the producer's name, version and
  /// closure, the canonical parameters and the inputs, each length-prefixed so no two recipes share an encoding.
  ///
  /// Computed afresh on each call (microseconds for typical parameters); the store calls it once per request.
  #[must_use]
  pub fn key(&self) -> Key {
    let mut hasher = blake3::Hasher::new_derive_key(KEY_CONTEXT);

    let mut field = |bytes: &[u8]| {
      hasher.update(&(bytes.len() as u64).to_le_bytes());
      hasher.update(bytes);
    };

    field(self.kind.as_bytes());
    field(self.producer.name.as_bytes());
    field(self.producer.version.as_bytes());
    field(self.producer.closure.as_bytes());

    let mut params = Vec::new();
    canonical(&self.params, &mut params);
    field(&params);
    field(&(self.inputs.len() as u64).to_le_bytes());

    for input in &self.inputs {
      field(input.as_bytes());
    }

    hasher.finalize().into()
  }
}

/// 2^53: every integer of smaller magnitude is exactly representable as an `f64`, so an integral float below it can be
/// written as the integer it equals.
const EXACT_F64: f64 = 9_007_199_254_740_992.0;

/// Writes `value` in the canonical form [`Recipe::key`] hashes. Independent of `serde_json`'s map ordering and of how
/// a number happened to be written.
///
/// # Arguments
///
/// * `value` - the parameters, or a part of them on recursion.
/// * `out` - the buffer the canonical bytes are appended to.
fn canonical(value: &serde_json::Value, out: &mut Vec<u8>) {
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
          #[expect(
            clippy::cast_possible_truncation,
            reason = "|float| < 2^53 and integral, so the cast is exact"
          )]
          let int = float as i64;

          int.to_string()
        } else {
          // Rust prints the shortest representation that round-trips, so this is a function of the value alone.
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

        canonical(item, out);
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
        canonical(item, out);
      }

      out.push(b'}');
    }
  }
}

#[cfg(test)]
mod tests {
  use serde_json::json;

  use super::*;

  type TestResult = Result<(), Box<dyn std::error::Error>>;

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
  fn keys_order_as_their_hex_does() {
    let mut keys: Vec<Key> = (0_u8..20).map(|i| Key::from(blake3::hash(&[i]))).collect();
    keys.sort();

    let hex: Vec<String> = keys.iter().map(Key::to_hex).collect();
    let mut sorted = hex.clone();
    sorted.sort();

    assert_eq!(hex, sorted);
  }
}
