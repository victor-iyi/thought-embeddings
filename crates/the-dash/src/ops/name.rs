//! The names an action carries, checked as they are read: each one argument of a command, never a flag.

use serde::{Deserialize, Serialize};
use the_store::Id;

use super::NAME_BYTES;

/// A name a `the` command takes as one argument: an experiment, an arm, a protocol, a dataset, a subject, a plan, a
/// run, a model or a device. It is checked as it is read, so a value that would read as a flag never reaches a
/// command.
///
/// # Examples
///
/// ```
/// use the_dash::ops::Name;
///
/// let name: Name = "demo".parse()?;
///
/// assert_eq!(name, "demo");
/// assert!("--scratch".parse::<Name>().is_err(), "it would read as a flag");
/// assert!(serde_json::from_str::<Name>(r#""a b""#).is_err(), "checked as it is read");
/// # Ok::<(), the_store::InvalidId>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Id)]
#[serde(try_from = "String")]
#[id(validate = word)]
pub struct Name(String);

/// Checks that `text` is one argument a command can take: not empty, at most [`NAME_BYTES`] bytes, with no space or
/// control character, and not starting with `-`, so it never reads as a flag.
fn word(text: &str) -> Result<(), &'static str> {
  let fits = !text.is_empty()
    && text.len() <= NAME_BYTES
    && !text.starts_with('-')
    && !text.chars().any(|c| c.is_control() || c.is_whitespace());

  if fits {
    Ok(())
  } else {
    Err("one word of at most 256 bytes, with no space or control character and no leading `-`")
  }
}

#[cfg(test)]
mod tests {
  use super::{NAME_BYTES, Name};

  #[test]
  fn a_name_is_one_short_word_that_never_reads_as_a_flag() {
    for good in ["demo", "S1", "metal:0", "plan.demo.demo.loso", "PLAN#3"] {
      assert!(good.parse::<Name>().is_ok(), "{good}");
    }

    for bad in ["", "-x", "--source=/", "a b", "a\nb", &"x".repeat(NAME_BYTES + 1)] {
      assert!(bad.parse::<Name>().is_err(), "{bad:?}");
    }

    assert_eq!(NAME_BYTES, 256, "the refusal's words name the bound");
  }
}
