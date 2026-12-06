//! Key arguments: a whole key, or enough of its first characters to name one artifact of the store.
//!
//! Listings print the first characters of a key, as `the datasets` does, so the commands that take a key accept the
//! same.

use std::str::FromStr;

use color_eyre::eyre::{Result, bail};
use the::store::{Key, Store};

/// The fewest characters a key prefix may have: short enough to type, long enough that a typo rarely names another
/// artifact.
const MIN_PREFIX: usize = 4;

/// The characters of a whole key, in hexadecimal.
const KEY_LEN: usize = 64;

/// How many matching keys an ambiguous prefix's error lists.
const LISTED: usize = 4;

/// A key argument: all [`KEY_LEN`] hexadecimal characters of a key, or its first [`MIN_PREFIX`] or more.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeyArg(String);

impl FromStr for KeyArg {
  type Err = String;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    if !(MIN_PREFIX..=KEY_LEN).contains(&text.len()) || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
      return Err(format!(
        "a key is {KEY_LEN} hexadecimal characters, or its first {MIN_PREFIX} or more"
      ));
    }

    Ok(Self(text.to_ascii_lowercase()))
  }
}

impl KeyArg {
  /// The key this argument names in `store`.
  ///
  /// A whole key is returned as it is, whether or not the store holds it. So each command says what a missing
  /// artifact means to it. A prefix is looked up with [`Store::resolve`] and must match exactly one key.
  ///
  /// # Errors
  ///
  /// An error if a prefix matches no artifact or more than one (the first few are listed), or the store cannot be
  /// listed.
  pub(super) fn resolve(&self, store: &Store) -> Result<Key> {
    if self.0.len() == KEY_LEN {
      return Ok(self.0.parse()?);
    }

    only(&self.0, &store.resolve(&self.0)?)
  }
}

/// The one key of `matching`, the keys whose hexadecimal form starts with `prefix`.
///
/// # Errors
///
/// An error naming `prefix` if `matching` is empty, or listing its first [`LISTED`] keys if it holds several.
fn only(prefix: &str, matching: &[Key]) -> Result<Key> {
  match matching {
    [] => bail!("no artifact in the local store has a key starting with {prefix}"),
    [one] => Ok(*one),
    several => {
      let listed: Vec<String> = several.iter().take(LISTED).map(Key::to_hex).collect();

      bail!(
        "{prefix} is ambiguous: {} keys start with it ({}{}); give more characters",
        several.len(),
        listed.join(", "),
        if several.len() > LISTED { ", ..." } else { "" }
      )
    }
  }
}

#[cfg(test)]
mod tests;
