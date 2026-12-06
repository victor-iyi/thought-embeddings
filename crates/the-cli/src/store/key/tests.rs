//! Tests of `the store key`.

use super::*;
use crate::tests::TestResult;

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
