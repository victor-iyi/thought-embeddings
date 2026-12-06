//! The short ids of a run and of an attempt: 16 lowercase hex digits each, written as that text.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use the_store::{InvalidHex, Key, ShortHex};

/// A run's short id: the first 16 hex digits of its key, as pins (`run.<id>`) and listings name it.
///
/// # Examples
///
/// ```
/// use the_runs::RunId;
/// use the_store::Key;
///
/// let key = Key::from_bytes([0xab; 32]);
/// let id = RunId::of(&key);
///
/// assert_eq!(id.to_string(), "abababababababab");
/// assert_eq!("abababababababab".parse::<RunId>()?, id);
/// assert_eq!(serde_json::to_string(&id)?, r#""abababababababab""#);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RunId(
  /// The key's first eight bytes.
  ShortHex,
);

impl RunId {
  /// The short id of the run whose key is `run`.
  #[must_use]
  pub fn of(run: &Key) -> Self {
    // A key has 32 bytes, so its first eight are always there.
    let head = run.as_bytes().first_chunk::<8>().copied().unwrap_or_default();

    Self(ShortHex::from_bytes(head))
  }
}

/// A run attempt's id: 16 hex digits drawn when the attempt begins, so no two attempts share one.
///
/// # Examples
///
/// ```
/// use the_runs::AttemptId;
///
/// let id: AttemptId = "0123456789abcdef".parse()?;
/// assert_eq!(id.to_string(), "0123456789abcdef");
/// assert!("0123".parse::<AttemptId>().is_err(), "an id is 16 digits");
/// # Ok::<(), the_store::InvalidHex>(())
/// ```
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AttemptId(
  /// The eight bytes the digits spell.
  ShortHex,
);

impl AttemptId {
  /// The id whose digits spell `bytes`.
  #[must_use]
  pub const fn from_bytes(bytes: [u8; 8]) -> Self {
    Self(ShortHex::from_bytes(bytes))
  }
}

/// `Display`, `Debug` and `FromStr` through the hex digits, for each id.
macro_rules! as_hex {
  ($($id:ident),+) => {$(
    impl fmt::Display for $id {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
      }
    }

    impl fmt::Debug for $id {
      fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, concat!(stringify!($id), "({})"), self.0)
      }
    }

    impl FromStr for $id {
      type Err = InvalidHex;

      fn from_str(text: &str) -> Result<Self, Self::Err> {
        text.parse().map(Self)
      }
    }
  )+};
}

as_hex!(RunId, AttemptId);
