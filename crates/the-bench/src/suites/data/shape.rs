//! The size of a synthetic results file, and what a file of that size holds, counted.
//!
//! A [`Shape`] says how many sentences a file has, how many words a sentence has, and how long their EEG is. It also
//! says, for every word, how the word's one fixation is held: the pattern is fixed, so a file of a shape is the same
//! on every run, and its fixations can be counted without building it. That count is a [`Census`]: what a parse that
//! read all of the file must report.

use the::adapter::samples::Precision;
use the::data::zuco::layout::{EEG_CHANNELS, ET_CHANNELS};
use the::data::zuco::{EtKind, SegmentKind, Summary};

/// One word in this many is never looked at: the last of each such run.
const SKIPPED: usize = 5;

// 24 and 5 share no factor, so a fifth of the words each turn below falls on are skipped instead: each of the three
// rare kinds is the fixation of one word in 30 over a long file.
/// Words in one round of the pattern that says how each word's fixation is held.
const ROUND: usize = 24;

/// The word of a round whose fixation is in no sentence's EEG.
const OWN_TURN: usize = 6;

/// The word of a round whose fixation starts as the end of its sentence's EEG.
const PREFIX_TURN: usize = 11;

/// The word of a round whose fixation has a NaN in place of its EEG.
const PLACEHOLDER_TURN: usize = 17;

/// The size of a results file.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
  /// Sentences.
  pub(super) sentences: usize,
  /// Rows of EEG recorded over each sentence.
  pub(super) rows: usize,
  /// Words in each sentence.
  pub(super) words: usize,
  /// Rows of EEG and of eye tracking in one fixation.
  pub(super) fixation_rows: usize,
}

/// How the one fixation of a word is held in the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fixation {
  /// The word was never looked at: it has no fixation.
  None,
  /// Its EEG is a run of rows of its sentence's EEG.
  Slice,
  /// Its EEG starts as the last rows of its sentence's EEG and goes on with rows of its own.
  PrefixSlice,
  /// Its EEG is in no sentence's EEG.
  Own,
  /// A NaN stands where its EEG would be; its eye tracking is there.
  Placeholder,
}

/// The signals a sentence is made from. Each has a seed of its own, so no two hold the same samples.
#[derive(Clone, Copy, Debug)]
pub(super) enum Part {
  /// The sentence's EEG.
  Eeg,
  /// The sentence's band power.
  Power,
  /// The EEG rows that only this word's fixation holds.
  Own(usize),
  /// The eye tracking of this word's fixation.
  Gaze(usize),
  /// This word's band power.
  WordPower(usize),
}

impl Shape {
  /// A full run: tens of megabytes of samples, with three seconds of EEG to a sentence.
  pub(super) const FULL: Self = Self {
    sentences: 24,
    rows: 1500,
    words: 12,
    fixation_rows: 100,
  };

  /// A quick run: the same structure, small enough to have one fixation of each rare kind.
  pub(super) const QUICK: Self = Self {
    sentences: 3,
    rows: 32,
    words: 6,
    fixation_rows: 4,
  };

  /// The row of its sentence's EEG at which the fixation of word number `word` starts.
  pub(super) fn onset(self, word: usize) -> usize {
    word * (self.rows / self.words.max(1))
  }

  /// Rows of a prefix slice that end its sentence's EEG; the rest of its rows are its own.
  pub(super) fn prefix_rows(self) -> usize {
    self.fixation_rows / 2
  }

  /// How the fixation of word number `word` of sentence number `sentence` is held.
  pub(super) fn fixation(self, sentence: usize, word: usize) -> Fixation {
    let index = sentence * self.words + word;

    if index % SKIPPED == SKIPPED - 1 {
      return Fixation::None;
    }

    match index % ROUND {
      OWN_TURN => Fixation::Own,
      PREFIX_TURN => Fixation::PrefixSlice,
      PLACEHOLDER_TURN => Fixation::Placeholder,
      _ => Fixation::Slice,
    }
  }

  /// The seed of signal `part` of sentence number `sentence`: no other signal of the file has it.
  pub(super) fn seed(self, sentence: usize, part: Part) -> u64 {
    let slot = match part {
      Part::Eeg => 0,
      Part::Power => 1,
      Part::Own(word) => 2 + 3 * word,
      Part::Gaze(word) => 3 + 3 * word,
      Part::WordPower(word) => 4 + 3 * word,
    };

    (sentence * (2 + 3 * self.words) + slot) as u64
  }

  /// What a file of this shape holds, counted.
  pub(super) fn census(self) -> Census {
    let mut census = Census {
      sentences: self.sentences as u64,
      words: (self.sentences * self.words) as u64,
      ..Census::default()
    };

    for sentence in 0..self.sentences {
      for word in 0..self.words {
        match self.fixation(sentence, word) {
          Fixation::None => {}
          Fixation::Slice => census.slices += 1,
          Fixation::PrefixSlice => census.prefix_slices += 1,
          Fixation::Own => census.own += 1,
          Fixation::Placeholder => census.placeholders += 1,
        }
      }
    }

    census
  }

  /// Bytes of every sample matrix of a file of this shape whose samples are of `precision`: the EEG of each
  /// sentence, and the EEG and the eye tracking of each fixation.
  pub(super) fn sample_bytes(self, precision: Precision) -> u64 {
    let census = self.census();
    let eeg_rows = (self.sentences * self.rows) as u64 + census.segments() * self.fixation_rows as u64;
    let gaze_rows = census.fixations() * self.fixation_rows as u64;

    (eeg_rows * EEG_CHANNELS as u64 + gaze_rows * ET_CHANNELS as u64) * precision.bytes() as u64
  }
}

/// What a file of a [`Shape`] holds, counted: what a parse that read all of it must report.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Census {
  /// Sentences.
  pub(super) sentences: u64,
  /// Words, looked at or not.
  pub(super) words: u64,
  /// Fixations whose EEG is a run of rows of a sentence's EEG.
  pub(super) slices: u64,
  /// Fixations whose EEG starts as the end of a sentence's EEG.
  pub(super) prefix_slices: u64,
  /// Fixations whose EEG is in no sentence's EEG.
  pub(super) own: u64,
  /// Fixations with a NaN in place of their EEG.
  pub(super) placeholders: u64,
}

impl Census {
  /// Fixations that have an EEG matrix.
  pub(super) fn segments(self) -> u64 {
    self.slices + self.prefix_slices + self.own
  }

  /// Fixations: every one of them has eye tracking.
  pub(super) fn fixations(self) -> u64 {
    self.segments() + self.placeholders
  }

  /// Whether `summary`, what a parse reported of a file of `shape`, counts everything that was written and found
  /// every fixation's EEG where it was put.
  pub(super) fn agrees(self, shape: Shape, summary: &Summary) -> bool {
    let rows = shape.fixation_rows as u64;
    let eeg = |kind: SegmentKind| summary.segments.eeg.get(kind.name()).copied().unwrap_or(0);
    let tracked = summary.segments.et.get(EtKind::Samples.name()).copied().unwrap_or(0);

    let counted = summary.sentences == self.sentences
      && summary.sentences_with_raw == self.sentences
      && summary.words == self.words
      && summary.segments.slots == self.fixations()
      && tracked == self.fixations();

    let placed = eeg(SegmentKind::Slice) == self.slices
      && eeg(SegmentKind::PrefixSlice) == self.prefix_slices
      && eeg(SegmentKind::Own) == self.own
      && eeg(SegmentKind::Other) == self.placeholders;

    let stored = summary.samples.eeg_rows == self.sentences * shape.rows as u64
      && summary.samples.segment_rows == self.segments() * rows
      && summary.samples.eeg_prefix_rows == self.prefix_slices * rows
      && summary.samples.eeg_own_rows == self.own * rows
      && summary.samples.et_rows == self.fixations() * rows;

    counted && placed && stored
  }
}

#[cfg(test)]
mod tests {
  use std::collections::HashSet;

  use super::*;

  #[test]
  fn every_fixation_of_a_shape_fits_inside_its_sentence_and_shares_no_row_with_another() {
    for shape in [Shape::FULL, Shape::QUICK] {
      assert!(shape.onset(shape.words - 1) + shape.fixation_rows <= shape.rows);
      assert!(shape.onset(1) >= shape.fixation_rows);

      assert!(
        (1..shape.fixation_rows).contains(&shape.prefix_rows()),
        "a prefix slice has rows in its sentence and rows of its own"
      );

      assert!(
        u16::try_from(shape.rows).is_ok(),
        "every time of the eye tracker is exact"
      );
    }
  }

  #[test]
  fn the_quick_file_has_one_fixation_of_each_rare_kind() {
    let census = Shape::QUICK.census();

    let expected = Census {
      sentences: 3,
      words: 18,
      slices: 12,
      prefix_slices: 1,
      own: 1,
      placeholders: 1,
    };

    assert_eq!(census, expected);
    assert_eq!((census.segments(), census.fixations()), (14, 15));
  }

  #[test]
  fn the_full_file_is_mostly_slices_and_its_samples_add_up() {
    let expected = Census {
      sentences: 24,
      words: 288,
      slices: 201,
      prefix_slices: 10,
      own: 10,
      placeholders: 10,
    };

    assert_eq!(Shape::FULL.census(), expected);

    // 36,000 rows of sentences and 22,100 of fixations, of 105 channels; 23,100 rows of eye tracking, of 4.
    let single = (58_100 * 105 + 23_100 * 4) * 4;

    assert_eq!(Shape::FULL.sample_bytes(Precision::Single), single);
    assert_eq!(Shape::FULL.sample_bytes(Precision::Double), 2 * single);
  }

  #[test]
  fn no_two_signals_of_a_file_share_a_seed() {
    let shape = Shape::QUICK;
    let mut seeds = HashSet::new();

    for sentence in 0..shape.sentences {
      let of_words = (0..shape.words).flat_map(|word| [Part::Own(word), Part::Gaze(word), Part::WordPower(word)]);

      for part in [Part::Eeg, Part::Power].into_iter().chain(of_words) {
        assert!(
          seeds.insert(shape.seed(sentence, part)),
          "sentence {sentence}, {part:?}"
        );
      }
    }

    assert_eq!(seeds.len(), shape.sentences * (2 + 3 * shape.words));
  }
}
