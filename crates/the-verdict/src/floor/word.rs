//! [`WordFloor`]: the brain-free floors of a word-level gallery, read from the gallery's [`WordFacts`].

use std::fmt;
use std::str::FromStr;
use std::sync::atomic::AtomicUsize;

use serde::{Deserialize, Serialize};
use the_store::Cancel;

use super::sources::{Characters, Frequency};
use crate::rank::{KS, Ranking, SCORE_BUDGET_BYTES, rank_counted};
use crate::{FloorNameError, Gallery, VerdictError, WordFacts};

/// A floor of a word-level gallery, scored from the gallery's [`WordFacts`] ([`Gallery::with_words`]).
///
/// The length, position and gaze floors of [`FloorSpec`](crate::FloorSpec) apply to word readings unchanged; these
/// two need what a word-count length cannot say.
///
/// # Examples
///
/// ```
/// use the_verdict::WordFloor;
///
/// assert_eq!(WordFloor::Characters { tol: 1 }.name(), "characters:1");
/// assert_eq!("frequency".parse(), Ok(WordFloor::Frequency));
/// let characters = [0, 1].map(|tol| WordFloor::Characters { tol });
/// assert_eq!(WordFloor::defaults(), [WordFloor::Frequency, characters[0], characters[1]]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WordFloor {
  /// Scores every candidate by how often its word occurs in the training text, `ln(1 + count)`, whatever the query:
  /// the retriever that always guesses the most frequent words.
  ///
  /// Its candidates rank the same for every query. On the unbalanced metric a frequent word's many readings reward
  /// it. On a balanced metric ([`Balanced`](crate::Balanced)) each word's queries share one weight, yet it is not at
  /// chance there: frequent words are the ones the test sentences hold, so when some vocabulary words are never
  /// queried its top-K holds more queried words than chance assumes. It is listed beside both.
  Frequency,
  /// Scores 1 when the candidate's word has as many characters as the query's, within `tol`, else 0; an unknown
  /// length scores 0.
  Characters {
    /// The character-count tolerance.
    tol: u32,
  },
}

impl WordFloor {
  /// The word floors a word-level scorecard lists: frequency, and characters at tolerance 0 and 1.
  #[must_use]
  pub const fn defaults() -> [Self; 3] {
    [
      Self::Frequency,
      Self::Characters { tol: 0 },
      Self::Characters { tol: 1 },
    ]
  }

  /// The floor's name, `frequency` or `characters:TOL`, which [`FromStr`] reads back.
  #[must_use]
  pub fn name(self) -> String {
    match self {
      Self::Frequency => "frequency".to_owned(),
      Self::Characters { tol } => format!("characters:{tol}"),
    }
  }
}

impl FromStr for WordFloor {
  type Err = FloorNameError;

  fn from_str(text: &str) -> Result<Self, Self::Err> {
    if text == "frequency" {
      return Ok(Self::Frequency);
    }

    match text.split_once(':') {
      Some(("characters", tol)) => {
        tol
          .parse()
          .map(|tol| Self::Characters { tol })
          .map_err(|_| FloorNameError::Tolerance {
            text: text.to_owned(),
            tol: tol.to_owned(),
          })
      }
      _ => Err(FloorNameError::Unknown(text.to_owned())),
    }
  }
}

impl fmt::Display for WordFloor {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Frequency => f.write_str("training word frequency"),
      Self::Characters { tol } => write!(f, "characters +-{tol}"),
    }
  }
}

/// Ranks `gallery` by the word floor `floor` at [`KS`], as [`floor_ranking`](crate::floor_ranking) ranks the others.
///
/// # Errors
///
/// [`VerdictError::Floor`] when the gallery carries no [`WordFacts`]; otherwise the errors of
/// [`rank`](crate::rank).
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
///
/// use the_store::Cancel;
/// use the_verdict::{
///   Frequencies, Gallery, GallerySpec, ReadingColumns, Readings, WordFacts, WordFloor, word_floor_ranking,
/// };
///
/// // Words 1 ("a") and 2 ("bb"); training read word 1 twice and word 2 once, the test reads each once.
/// let readings = Readings::new(ReadingColumns {
///   subjects: vec!["A".into()],
///   tasks: vec!["read".into()],
///   subject: vec![0; 5],
///   task: vec![0; 5],
///   stimulus: vec![1, 1, 2, 1, 2],
///   length: vec![1; 5],
///   recording: None,
/// })?;
/// let frequencies = Frequencies::of(&readings, &[0, 1, 2]);
/// let facts = Arc::new(WordFacts::new(frequencies.clone(), [(1, "a"), (2, "bb")]));
/// let gallery = Gallery::vocab(GallerySpec::Vocab { top: 2 }, &readings, &[3, 4], &[1, 2], &frequencies)?;
/// let gallery = gallery.with_words(facts);
///
/// let ranking = word_floor_ranking(WordFloor::Frequency, &gallery, &Cancel::new())?;
///
/// assert_eq!(ranking.rank, [1.0, 2.0], "the more frequent word ranks first for every query");
/// # Ok::<(), the_verdict::VerdictError>(())
/// ```
pub fn word_floor_ranking(floor: WordFloor, gallery: &Gallery, cancel: &Cancel) -> Result<Ranking, VerdictError> {
  let words: &WordFacts = gallery.words().ok_or_else(|| VerdictError::Floor {
    floor: floor.to_string(),
    reason: "the gallery carries no word facts".into(),
  })?;

  match floor {
    WordFloor::Frequency => rank_counted(
      gallery,
      &Frequency::new(gallery, words),
      &KS,
      true,
      cancel,
      SCORE_BUDGET_BYTES,
      &AtomicUsize::new(0),
    ),
    WordFloor::Characters { tol } => rank_counted(
      gallery,
      &Characters::new(gallery, words, tol),
      &KS,
      true,
      cancel,
      SCORE_BUDGET_BYTES,
      &AtomicUsize::new(0),
    ),
  }
}
