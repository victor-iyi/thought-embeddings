//! The level of a text unit, and the code it is stored under.

use serde::{Deserialize, Serialize};
use the_store::Closed;

/// The level of a text unit: what kind of stimulus a [`ContentId`](crate::ContentId) names.
///
/// The level is part of the id, so the word `Stop` and the one-word sentence `Stop` are two units. Its code is
/// stored in the [`unit::LEVEL`](crate::layout::unit::LEVEL) column of [`TEXT_UNITS`](crate::layout::TEXT_UNITS) and
/// hashed into every id.
///
/// # Examples
///
/// ```
/// use the_ir::Level;
///
/// assert_eq!(Level::from_code(Level::Word.code()), Some(Level::Word));
/// assert_eq!(Level::from_column(u64::from(Level::Word.code())), Some(Level::Word));
/// assert_eq!((Level::from_code(6), Level::from_column(u64::MAX)), (None, None));
/// assert_eq!(Level::Word.name(), "word");
/// assert_eq!(Level::from_name("character"), Some(Level::Character));
/// assert_eq!(Level::from_name("Word"), None, "names are matched exactly");
/// assert_eq!(Level::ALL[3], Level::Label);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
#[closed(code)]
#[repr(u8)]
pub enum Level {
  /// A passage, story or document.
  Passage = 0,
  /// A sentence.
  Sentence = 1,
  /// A word.
  Word = 2,
  /// A label naming what a trial was about (a concept, a cued word, an image class).
  Label = 3,
  /// A character, for scripts whose readers or sources time characters rather than words (Chinese).
  Character = 4,
  /// A phoneme, for listening data aligned below the word.
  Phoneme = 5,
}

impl Level {
  /// The level stored in a [`unit::LEVEL`](crate::layout::unit::LEVEL) cell, or `None` for a value no level has.
  #[must_use]
  pub fn from_column(column: u64) -> Option<Self> {
    u8::try_from(column).ok().and_then(Self::from_code)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn levels_round_trip_through_codes_and_names_and_names_are_the_serde_form() -> serde_json::Result<()> {
    for (code, level) in Level::ALL.into_iter().enumerate() {
      assert_eq!(usize::from(level.code()), code, "ALL is in code order");
      assert_eq!(Level::from_code(level.code()), Some(level));
      assert_eq!(Level::from_column(u64::from(level.code())), Some(level));
      assert_eq!(Level::from_name(level.name()), Some(level));
      assert_eq!(serde_json::to_value(level)?, level.name());
    }

    assert_eq!((Level::from_code(6), Level::from_column(u64::MAX)), (None, None));
    assert_eq!((Level::from_column(256), Level::from_column(6)), (None, None));

    // Golden: the names are written into recording.json and dataset.json, and the code is hashed into every content
    // id, so neither may change.
    assert_eq!(
      serde_json::to_string(&Level::ALL)?,
      r#"["passage","sentence","word","label","character","phoneme"]"#
    );

    assert_eq!(Level::ALL.map(Level::code), [0, 1, 2, 3, 4, 5]);
    assert_eq!((Level::from_name(""), Level::from_name(" word")), (None, None));

    Ok(())
  }
}
