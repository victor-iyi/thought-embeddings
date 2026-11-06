//! Content keys: a BLAKE3 digest of what produced an artifact.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::StoreError;
use crate::finite;
use crate::producer::Producer;

/// Domain-separation context for artifact keys. Changing it invalidates every key ever made.
const KEY_CONTEXT: &str = "zte-rs 2026-11 artifact key v1";

/// A 256-bit content key, written as 64 lowercase hex characters.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Key([u8; 32]);

impl Key {
  /// Wraps raw digest bytes.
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

  /// The first two hex characters, used to shard the object directory.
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
  /// Starts a recipe with no inputs and no parameters.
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
  /// # Errors
  ///
  /// [`StoreError::Params`] if `params` holds a NaN or an infinity, or cannot be serialised.
  pub fn params(mut self, params: &impl Serialize) -> Result<Self, StoreError> {
    finite::check(params).map_err(|source| StoreError::Params { source })?;
    self.params = serde_json::to_value(params).map_err(|source| StoreError::Params { source })?;
    Ok(self)
  }

  /// The content key of this recipe.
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

/// Largest integer every `f64` below it represents exactly (2^53).
const EXACT_F64: f64 = 9_007_199_254_740_992.0;

/// Writes `value` in the canonical form [`Recipe::key`] hashes. Independent of `serde_json`'s map ordering and of how
/// a number happened to be written.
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
