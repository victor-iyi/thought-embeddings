//! Fixed-length digests written as lowercase hex: a SHA-256, a commit, a short fingerprint.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::key::Key;

/// Every byte's two hex characters, so a byte is written as a slice of this, with no formatting machinery.
const PAIRS: &str = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f\
                     202122232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f\
                     404142434445464748494a4b4c4d4e4f505152535455565758595a5b5c5d5e5f\
                     606162636465666768696a6b6c6d6e6f707172737475767778797a7b7c7d7e7f\
                     808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f\
                     a0a1a2a3a4a5a6a7a8a9aaabacadaeafb0b1b2b3b4b5b6b7b8b9babbbcbdbebf\
                     c0c1c2c3c4c5c6c7c8c9cacbcccdcecfd0d1d2d3d4d5d6d7d8d9dadbdcdddedf\
                     e0e1e2e3e4e5e6e7e8e9eaebecedeeeff0f1f2f3f4f5f6f7f8f9fafbfcfdfeff";

/// `N` bytes, written and read as `2 * N` lowercase hex characters.
///
/// Reading is strict: exactly `2 * N` characters, each `0-9` or `a-f`, so one digest has one spelling and two
/// spellings never compare unequal for the same bytes. It serialises as its hex string and orders bytewise, which is
/// also the order of its text.
///
/// # Examples
///
/// ```
/// use the_store::{CommitSha, Hex, Sha256};
///
/// let digest: Sha256 = blake3::hash(b"bytes").into();
/// let text = digest.to_string();
/// assert_eq!(text.len(), 64);
/// assert_eq!(text.parse::<Sha256>()?, digest);
///
/// let commit: CommitSha = "97fb58d0a1b2c3d4e5f60718293a4b5c6d7e8f90".parse()?;
/// assert_eq!(serde_json::to_string(&commit)?, r#""97fb58d0a1b2c3d4e5f60718293a4b5c6d7e8f90""#);
///
/// assert!("ABCD".parse::<Hex<2>>().is_err(), "uppercase is refused");
/// assert!("abc".parse::<Hex<2>>().is_err(), "so is the wrong length");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Hex<const N: usize>(
  /// The bytes.
  [u8; N],
);

/// A SHA-256 or BLAKE3 digest: 32 bytes, 64 hex characters.
pub type Sha256 = Hex<32>;

/// A git commit id: 20 bytes, 40 hex characters.
pub type CommitSha = Hex<20>;

/// A short fingerprint: 8 bytes, 16 hex characters.
pub type ShortHex = Hex<8>;

impl<const N: usize> Hex<N> {
  /// How many hex characters the text form has.
  pub const CHARS: usize = 2 * N;

  /// Wraps raw bytes; any `N` bytes are a value.
  #[must_use]
  pub const fn from_bytes(bytes: [u8; N]) -> Self {
    Self(bytes)
  }

  /// The raw bytes.
  #[must_use]
  pub const fn as_bytes(&self) -> &[u8; N] {
    &self.0
  }

  /// The value of one lowercase hex character, or `None`.
  const fn nibble(char: u8) -> Option<u8> {
    match char {
      b'0'..=b'9' => Some(char - b'0'),
      b'a'..=b'f' => Some(char - b'a' + 10),
      _ => None,
    }
  }

  /// Reads `2 * N` lowercase hex characters, or `None` for anything else; usable in a `const`.
  #[must_use]
  pub const fn parse_lower(text: &str) -> Option<Self> {
    let text = text.as_bytes();

    if text.len() != 2 * N {
      return None;
    }

    let mut bytes = [0; N];
    let mut at = 0;

    while at < N {
      let (Some(high), Some(low)) = (Self::nibble(text[2 * at]), Self::nibble(text[2 * at + 1])) else {
        return None;
      };

      bytes[at] = (high << 4) | low;
      at += 1;
    }

    Some(Self(bytes))
  }
}

/// Text that is not `chars` lowercase hex characters.
///
/// # Examples
///
/// ```
/// let error = "xyz".parse::<the_store::ShortHex>().unwrap_err();
/// assert_eq!(error.to_string(), "'xyz' is not 16 lowercase hex characters");
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("'{found}' is not {chars} lowercase hex characters")]
pub struct InvalidHex {
  /// How many characters were expected.
  pub chars: usize,
  /// The text refused.
  pub found: String,
}

impl<const N: usize> FromStr for Hex<N> {
  type Err = InvalidHex;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    Self::parse_lower(text).ok_or_else(|| InvalidHex {
      chars: Self::CHARS,
      found: text.to_owned(),
    })
  }
}

impl<const N: usize> fmt::Display for Hex<N> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for byte in self.0 {
      let at = 2 * usize::from(byte);

      f.write_str(&PAIRS[at..at + 2])?;
    }

    Ok(())
  }
}

impl<const N: usize> fmt::Debug for Hex<N> {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    write!(f, "Hex({self})")
  }
}

impl<const N: usize> From<[u8; N]> for Hex<N> {
  fn from(bytes: [u8; N]) -> Self {
    Self(bytes)
  }
}

impl From<blake3::Hash> for Hex<32> {
  fn from(hash: blake3::Hash) -> Self {
    Self(*hash.as_bytes())
  }
}

impl From<Key> for Hex<32> {
  fn from(key: Key) -> Self {
    Self(*key.as_bytes())
  }
}

impl From<Hex<32>> for Key {
  fn from(hex: Hex<32>) -> Self {
    Self::from_bytes(hex.0)
  }
}

// `collect_str` lets a writer such as serde_json take the text straight from `Display`, without a `String` between.
impl<const N: usize> Serialize for Hex<N> {
  fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(self)
  }
}

impl<'de, const N: usize> Deserialize<'de> for Hex<N> {
  fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    /// Reads the value from the string a deserializer shows it.
    struct Visitor<const N: usize>;

    impl<const N: usize> serde::de::Visitor<'_> for Visitor<N> {
      type Value = Hex<N>;

      fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} lowercase hex characters", Hex::<N>::CHARS)
      }

      fn visit_str<E: serde::de::Error>(self, text: &str) -> Result<Hex<N>, E> {
        text.parse().map_err(E::custom)
      }
    }

    deserializer.deserialize_str(Visitor)
  }
}

#[cfg(test)]
mod tests {
  use super::{Hex, Key, PAIRS, Sha256};
  use crate::testing::TestResult;

  #[test]
  fn the_pair_table_spells_every_byte() {
    for byte in 0..=255_u8 {
      let at = 2 * usize::from(byte);

      assert_eq!(&PAIRS[at..at + 2], format!("{byte:02x}"));
    }
  }

  #[test]
  fn a_digest_and_a_key_are_the_same_bytes_and_the_same_text() -> TestResult {
    let key = Key::from(blake3::hash(b"x"));
    let digest = Sha256::from(key);

    assert_eq!(digest.to_string(), key.to_hex());
    assert_eq!(Key::from(digest), key);
    assert_eq!(serde_json::to_string(&digest)?, serde_json::to_string(&key)?);

    Ok(())
  }

  #[test]
  fn only_lowercase_text_of_the_exact_length_is_read() -> TestResult {
    assert_eq!("00ff".parse::<Hex<2>>()?, Hex::from_bytes([0x00, 0xff]));

    for refused in ["00FF", "00f", "00fff", "0g00", "", " 0ff"] {
      assert!(refused.parse::<Hex<2>>().is_err(), "{refused:?}");
    }

    assert!(serde_json::from_str::<Hex<2>>(r#""00FF""#).is_err());
    assert_eq!(serde_json::from_str::<Hex<2>>(r#""00ff""#)?, Hex::from_bytes([0, 255]));

    Ok(())
  }
}
