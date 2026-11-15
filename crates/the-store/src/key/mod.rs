//! Content keys: a BLAKE3 digest of what produced an artifact.
//!
//! A [`Recipe`] names a computation (its kind, inputs, parameters and producer); [`Recipe::key`] hashes it into a
//! [`Key`], the name the artifact is stored under. Two recipes with the same key are the same computation, so the
//! store runs it once.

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
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Key(
  /// The 32 digest bytes.
  [u8; 32],
);

impl Key {
  /// Wraps raw digest bytes, in the order BLAKE3 outputs them. Nothing is checked: any 32 bytes are a key.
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
    self.hex().to_owned()
  }

  // Paths and messages are built from a key on every store request; this form costs no allocation.
  /// The key as 64 lowercase hex characters held on the stack, for callers that only borrow the text.
  pub(crate) fn hex(&self) -> impl std::ops::Deref<Target = str> + use<> {
    blake3::Hash::from_bytes(self.0).to_hex()
  }

  /// The first two hex characters: the subdirectory of `objects/` the artifact lives in.
  ///
  /// Sharding this way keeps any one directory to about 1/256 of the store.
  #[must_use]
  pub fn shard(&self) -> String {
    format!("{:02x}", self.0[0])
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

// Written by hand so that a key goes to and from its hex text without an owned `String` on the way: a manifest holds
// one key per file, and a listing reads every manifest.
impl Serialize for Key {
  fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&self.hex())
  }
}

impl<'de> Deserialize<'de> for Key {
  fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    /// Reads a key from the string a deserializer shows it.
    struct HexKey;

    impl serde::de::Visitor<'_> for HexKey {
      type Value = Key;

      fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a key: 64 hex characters")
      }

      fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<Key, E> {
        text.parse().map_err(E::custom)
      }
    }

    deserializer.deserialize_str(HexKey)
  }
}

impl fmt::Display for Key {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(&self.hex())
  }
}

impl fmt::Debug for Key {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "Key({})", &self.hex()[..16])
  }
}

// Parameters are hashed as canonical JSON (object keys sorted), so the order a caller builds them in never changes the
// key; input order is semantic and is kept.
/// Everything that determines an artifact: its kind, its inputs, its parameters and its producer.
///
/// Two recipes with the same key are the same computation. Build one with [`Recipe::new`], then [`Recipe::input`]
/// (or [`Recipe::inputs`]) and [`Recipe::params`]; the manifest stores it whole, so an artifact always records how
/// it was made.
///
/// # Examples
///
/// ```
/// use the_store::{Key, Recipe, producer};
///
/// # fn main() -> Result<(), the_store::StoreError> {
/// let recording = Key::from(blake3::hash(b"the recording this is computed from"));
///
/// let epochs = Recipe::new("views.epochs", producer!("doc/views", 1))
///   .input(recording)
///   .params(&serde_json::json!({ "window": 350, "step": 50 }))?;
///
/// // The same computation, written another way: the key is the same, so the store runs it once.
/// let again = Recipe::new("views.epochs", producer!("doc/views", 1))
///   .input(recording)
///   .params(&serde_json::json!({ "step": 50, "window": 350.0 }))?;
///
/// assert_eq!(epochs.key(), again.key(), "parameter order and 350 against 350.0 do not matter");
///
/// // Another parameter, another input or another producer version is another computation.
/// let wider = epochs.clone().params(&serde_json::json!({ "window": 500, "step": 50 }))?;
/// let newer = Recipe { producer: producer!("doc/views", 2), ..epochs.clone() };
///
/// assert_ne!(epochs.key(), wider.key());
/// assert_ne!(epochs.key(), newer.key());
/// # Ok(())
/// # }
/// ```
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
  /// `kind` says what the artifact is, as a dotted name such as `ingest.l2.raw_samples`. `producer` is the code that
  /// makes it, usually from [`producer!`](crate::producer!). Both are part of the key.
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

  /// Adds an input: something this artifact is computed from.
  ///
  /// An input is an artifact's key, a source file's fingerprint ([`Store::fingerprint`](crate::Store::fingerprint)),
  /// or a [`Manifest::group_hash`](crate::Manifest::group_hash) over the part of an artifact this recipe reads. The
  /// last gives early cutoff: while those bytes stay the same, nothing here is re-keyed.
  ///
  /// Inputs are kept in the order added, and the order is part of the key. Garbage collection follows an input that
  /// is an artifact key to keep that artifact alive. A group hash names no artifact, so pin the source too.
  #[must_use]
  pub fn input(mut self, key: Key) -> Self {
    self.inputs.push(key);
    self
  }

  /// Adds several inputs at once, in the order given: the same as [`Recipe::input`] for each.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Key, Recipe, producer};
  ///
  /// let parts = [Key::from(blake3::hash(b"part 0")), Key::from(blake3::hash(b"part 1"))];
  /// let all = Recipe::new("demo.joined", producer!("doc/inputs", 1)).inputs(parts);
  /// let one_by_one = Recipe::new("demo.joined", producer!("doc/inputs", 1)).input(parts[0]).input(parts[1]);
  /// assert_eq!(all.key(), one_by_one.key());
  /// ```
  #[must_use]
  pub fn inputs(mut self, keys: impl IntoIterator<Item = Key>) -> Self {
    self.inputs.extend(keys);
    self
  }

  // The canonical form sorts object keys bytewise (whatever map type serde uses) and writes an integral float as the
  // integer it equals, so `350` and `350.0` (from Python or Rust) give one key. `serde_json` would turn NaN and
  // infinities into `null`, which would give them `null`'s key, so they are refused first.
  /// Sets the parameters from any serialisable value; a NaN or infinity anywhere in it is refused.
  ///
  /// Parameters are everything that changes the output and is not an input: pass a `serde_json::Value` or a struct.
  /// They replace any parameters set before. The key sees them in canonical form: object keys sorted bytewise, and a
  /// float equal to an integer below 2^53 written as that integer.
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

  /// The content key of this recipe: the name its artifact is stored under.
  ///
  /// It is BLAKE3 in derive-key mode over the kind, the producer's name, version and closure, the canonical
  /// parameters and the inputs. Each field is length-prefixed, so no two recipes share an encoding.
  ///
  /// The key is computed afresh on each call, which is cheap: a few small hashes. The store calls it once per
  /// request, and once more for each manifest it reads back, to check that the manifest describes its key.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::{Key, Recipe, producer};
  ///
  /// let (a, b) = (Key::from(blake3::hash(b"a")), Key::from(blake3::hash(b"b")));
  /// let recipe = Recipe::new("demo.joined", producer!("doc/key", 1));
  ///
  /// // The key is a function of the recipe alone: the same on every call, on every machine.
  /// assert_eq!(recipe.clone().inputs([a, b]).key(), recipe.clone().inputs([a, b]).key());
  ///
  /// // The order of the inputs is part of it.
  /// assert_ne!(recipe.clone().inputs([a, b]).key(), recipe.inputs([b, a]).key());
  /// ```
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

// A vector takes every byte it is handed, and a string or an integer always has a JSON form, so neither helper
// below can fail. Both write straight into `out`: the key is computed for every manifest read, and a `String` per
// number, string and object name would make that cost the allocator's.
/// Appends `text` to `out` as a JSON string, quoted and escaped.
fn push_text(text: &str, out: &mut Vec<u8>) {
  let _written = serde_json::to_writer(&mut *out, text);
}

/// Appends `int` to `out` in decimal.
fn push_int(int: impl fmt::Display, out: &mut Vec<u8>) {
  use std::io::Write as _;

  let _written = write!(out, "{int}");
}

/// Appends `value` to `out` in the canonical form [`Recipe::key`] hashes.
///
/// The form does not depend on `serde_json`'s map ordering or on how a number happened to be written.
fn canonical(value: &serde_json::Value, out: &mut Vec<u8>) {
  use std::io::Write as _;

  use serde_json::Value;

  match value {
    Value::Null => out.extend_from_slice(b"null"),
    Value::Bool(flag) => out.extend_from_slice(if *flag { b"true" } else { b"false" }),
    Value::Number(number) => {
      if let Some(int) = number.as_i64() {
        push_int(int, out);
      } else if let Some(int) = number.as_u64() {
        push_int(int, out);
      } else {
        let float = number.as_f64().unwrap_or(f64::NAN);

        if float.fract() == 0.0 && float.abs() < EXACT_F64 {
          #[expect(
            clippy::cast_possible_truncation,
            reason = "|float| < 2^53 and integral, so the cast is exact"
          )]
          let int = float as i64;

          push_int(int, out);
        } else {
          // Rust prints the shortest representation that round-trips, so this is a function of the value alone.
          let _written = write!(out, "{float:?}");
        }
      }
    }
    Value::String(text) => push_text(text, out),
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

        push_text(name, out);
        out.push(b':');
        canonical(item, out);
      }

      out.push(b'}');
    }
  }
}

#[cfg(test)]
mod tests;
