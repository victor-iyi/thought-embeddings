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
mod tests {
  use super::*;

  /// What each test returns: its first error fails it.
  type TestResult = Result<(), Box<dyn std::error::Error>>;

  /// A key made of `digit` repeated, but for its last character.
  fn key(digit: char, last: char) -> Result<Key, Box<dyn std::error::Error>> {
    let mut text = digit.to_string().repeat(KEY_LEN - 1);
    text.push(last);

    Ok(text.parse()?)
  }

  /// The one key of `keys` that starts with `prefix`, as [`only`] rules on the keys that do.
  fn unique(prefix: &str, keys: &[Key]) -> Result<Key> {
    let matching: Vec<Key> = keys
      .iter()
      .copied()
      .filter(|key| key.to_hex().starts_with(prefix))
      .collect();

    only(prefix, &matching)
  }

  #[test]
  fn an_argument_is_a_whole_key_or_a_hexadecimal_prefix_of_four_or_more_characters() {
    let (whole, too_long) = ("ab".repeat(KEY_LEN / 2), "a".repeat(KEY_LEN + 1));

    for accepted in ["abcd", "ABCDEF01", whole.as_str()] {
      assert_eq!(
        accepted.parse::<KeyArg>().map(|arg| arg.0),
        Ok(accepted.to_ascii_lowercase()),
        "{accepted}"
      );
    }

    for refused in ["", "abc", "not-a-key", "abcg", too_long.as_str()] {
      assert!(refused.parse::<KeyArg>().is_err(), "{refused:?} was accepted");
    }
  }

  #[test]
  fn a_prefix_names_the_one_key_it_starts_and_no_other() -> TestResult {
    let keys = [key('a', '1')?, key('a', '2')?, key('b', '1')?];

    assert_eq!(unique("bbbb", &keys)?, keys[2]);

    assert_eq!(
      unique(&keys[0].to_hex()[..KEY_LEN - 1], &keys).ok(),
      None,
      "two keys share it"
    );

    assert_eq!(unique(&keys[1].to_hex(), &keys)?, keys[1]);

    let none = unique("cccc", &keys).err().ok_or("no key starts with it")?;
    assert!(none.to_string().contains("no artifact"), "{none}");

    let ambiguous = unique("aaaa", &keys).err().ok_or("two keys start with it")?;

    assert!(
      ambiguous.to_string().contains("2 keys start with it")
        && ambiguous.to_string().contains(&keys[0].to_hex())
        && ambiguous.to_string().contains(&keys[1].to_hex()),
      "{ambiguous}"
    );

    Ok(())
  }

  #[test]
  fn an_ambiguous_prefix_lists_only_the_first_few_keys() -> TestResult {
    let keys: Vec<Key> = "123456".chars().map(|last| key('a', last)).collect::<Result<_, _>>()?;

    let error = unique("aaaa", &keys).err().ok_or("six keys start with it")?.to_string();

    assert!(
      error.contains("6 keys start with it") && error.contains(", ...)"),
      "{error}"
    );

    assert_eq!(error.matches(&"a".repeat(KEY_LEN - 1)).count(), LISTED, "{error}");

    Ok(())
  }

  #[test]
  fn a_whole_key_is_taken_as_it_is_without_asking_the_store() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let absent = key('c', 'd')?;

    assert_eq!(absent.to_hex().parse::<KeyArg>()?.resolve(&store)?, absent);

    let prefix: KeyArg = "cccc".parse()?;
    assert!(prefix.resolve(&store).is_err(), "an empty store holds no such key");

    Ok(())
  }

  #[test]
  fn a_prefix_is_looked_up_among_the_keys_the_store_holds() -> TestResult {
    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let recipe = the::store::Recipe::new("test.key", the::store::producer!("the-cli/test", 1));

    let (artifact, _) = store.get_or_create(
      &recipe,
      the::store::Determinism::Exact,
      |dir| -> Result<(), the::store::BoxError> {
        std::fs::write(dir.join("a.txt"), "a")?;
        Ok(())
      },
    )?;

    let held = artifact.key();
    let prefix: KeyArg = held.to_hex()[..8].to_ascii_uppercase().parse()?;

    assert_eq!(prefix.resolve(&store)?, held);

    Ok(())
  }
}
