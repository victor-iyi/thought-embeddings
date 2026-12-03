//! The `cohort` fixture: a reading dataset of any size, for a caller that needs more data than the fixed fixtures
//! hold (a benchmark, a test of scale).

use the_ir::{ChannelKind, DatasetId, Event, EventKind, IrError, Level, Paradigm, SignalForm, StreamKind, Unit};
use the_store::{Key, Store};

use crate::testing::build::{card, id, montage, publish_as};

/// How large a [`cohort`] dataset is, and where everything in it lies.
///
/// Every count a test or a benchmark may want to compare with follows from the four fields, so the methods here give
/// them without a dataset being built.
///
/// # Examples
///
/// ```
/// use the_view::testing::CohortSize;
///
/// let size = CohortSize::SMALL;
/// assert_eq!((size.subjects, size.sentences, size.words, size.channels), (4, 4, 5, 2));
/// assert_eq!(size.recordings(), 8, "each subject does two tasks");
/// assert_eq!(size.stimuli(), 6, "the second task starts half-way through the first one's sentences");
/// assert_eq!(size.sentence_rows(), 5 * 40);
///
/// // Words 0 to 4 are looked at 0, 1, 2, 3 and 0 times.
/// assert_eq!(size.fixations_in_a_sentence(), 6);
/// assert_eq!(CohortSize::fixation(2, 1), (2 * 40 + 12, 10), "its second fixation: later, and longer");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CohortSize {
  /// Subjects. Each does both tasks, so each has two recordings. A split needs four of them.
  pub subjects: usize,
  /// Sentences a subject reads in one task. At least two, so the tasks share some and differ in some.
  pub sentences: usize,
  /// Words in each sentence. At least two: the NaN rows lie on the second.
  pub words: usize,
  /// Channels of the one stream. At least one.
  pub channels: usize,
}

impl CohortSize {
  /// The tasks every subject does, one recording each, in recording order.
  pub const TASKS: [&'static str; 2] = ["listen", "read"];

  /// The name of every recording's one stream.
  pub const STREAM: &'static str = "eeg";

  /// Samples per second of the stream.
  pub const RATE_HZ: f64 = 500.0;

  /// Rows of the stream one word takes.
  pub const WORD_ROWS: usize = 40;

  /// Rows from the start of one fixation on a word to the start of the next.
  pub const FIXATION_STEP: usize = 12;

  /// One sentence in this many has NaN rows: the one a subject reads second, then every fourth after it.
  pub const NAN_EVERY: usize = 4;

  /// The NaN rows of such a sentence, counted from its start: every channel of ten rows of its second word, which
  /// covers that word's one fixation whole.
  pub const NAN_ROWS: std::ops::Range<usize> = Self::WORD_ROWS..Self::WORD_ROWS + 10;

  /// The fewest subjects a split takes, with a handful of short sentences: built in a moment.
  pub const SMALL: Self = Self {
    subjects: 4,
    sentences: 4,
    words: 5,
    channels: 2,
  };

  /// Recordings: one per subject and task, subject by subject, as the dataset index lists them.
  #[must_use]
  pub const fn recordings(self) -> usize {
    self.subjects * Self::TASKS.len()
  }

  /// Distinct sentences over both tasks.
  #[must_use]
  pub const fn stimuli(self) -> usize {
    self.sentences + self.sentences / 2
  }

  /// The stimulus a subject reads at `position` in task number `task`: the second task starts half-way through the
  /// sentences of the first.
  #[must_use]
  pub const fn stimulus(self, task: usize, position: usize) -> usize {
    task * (self.sentences / 2) + position
  }

  /// Rows of the stream in one sentence's span.
  #[must_use]
  pub const fn sentence_rows(self) -> usize {
    self.words * Self::WORD_ROWS
  }

  /// How many times word number `word` of a sentence is looked at: none, once, twice, three times, and round again.
  #[must_use]
  pub const fn fixations_on(word: usize) -> usize {
    word % 4
  }

  /// Fixation number `fixation` on word number `word`: its first row, counted from the start of the sentence, and
  /// its rows.
  ///
  /// The first fixation on a word is 8 rows long and every later one 10. So the longest fixation on a word is a tie
  /// between the later ones, which a policy has to break.
  #[must_use]
  pub const fn fixation(word: usize, fixation: usize) -> (usize, usize) {
    let rows = if fixation == 0 { 8 } else { 10 };

    (word * Self::WORD_ROWS + fixation * Self::FIXATION_STEP, rows)
  }

  /// Fixations on the words of one sentence.
  #[must_use]
  pub fn fixations_in_a_sentence(self) -> usize {
    (0..self.words).map(Self::fixations_on).sum()
  }

  /// Whether the sentence a subject reads at `position` in a task has NaN rows ([`Self::NAN_ROWS`]).
  #[must_use]
  pub const fn has_nan(position: usize) -> bool {
    position % Self::NAN_EVERY == 1
  }

  /// The text of stimulus `stimulus`: its words, each found in no other stimulus, so no two stimuli are
  /// near-duplicates.
  #[must_use]
  pub fn text(self, stimulus: usize) -> String {
    (0..self.words)
      .map(|word| Self::word(stimulus, word))
      .collect::<Vec<_>>()
      .join(" ")
  }

  /// Word number `word` of stimulus `stimulus`.
  #[must_use]
  pub fn word(stimulus: usize, word: usize) -> String {
    format!("s{stimulus}w{word}")
  }

  /// The sample at `row` of the stream of the recording at position `recording` of the dataset index, on `channel`,
  /// where it is not NaN.
  ///
  /// A multiple of 1/8 below 512, so it is exact in f32. It differs between neighbouring rows, channels and
  /// recordings, which is what catches a read of the wrong row or the wrong stride.
  #[must_use]
  #[expect(
    clippy::cast_precision_loss,
    reason = "the value is below 4096, so it is an exact f32"
  )]
  pub fn sample(recording: usize, row: usize, channel: usize) -> f32 {
    let mixed = recording
      .wrapping_mul(131)
      .wrapping_add(row.wrapping_mul(17))
      .wrapping_add(channel.wrapping_mul(5));

    (mixed % 4096) as f32 / 8.0
  }

  /// A short name for this size: what tells two sizes built under one dataset id apart.
  fn variant(self) -> String {
    format!(
      "cohort {}x{}x{}x{}",
      self.subjects, self.sentences, self.words, self.channels
    )
  }
}

/// Builds and pins dataset `id`: `size.subjects` subjects reading sentences, one fixation at a time.
///
/// Every subject (`P000001`, `P000002`, ...) reads in two tasks ([`CohortSize::TASKS`]), and each task is one
/// recording with one neural stream ([`CohortSize::STREAM`], segmented, [`CohortSize::RATE_HZ`]). Recordings come
/// subject by subject, each subject's tasks in that order. This is also the order of the dataset index, so a
/// recording's position there is its ordinal here. The second task starts half-way through the sentences of the
/// first, so the two tasks share half of what they read.
///
/// A sentence is one span of the stream and one sentence event over all of it. Under the sentence sits one event
/// per word (its text the sentence presented, its word the word), and under each word the fixations on it
/// ([`CohortSize::fixations_on`], [`CohortSize::fixation`]). One sentence in four holds NaN rows
/// ([`CohortSize::has_nan`]). Every other sample is [`CohortSize::sample`] of its row in the stream.
///
/// The same `size` gives the same bytes on every machine. Two sizes may share one `id` in one store: the later one
/// takes the pin.
///
/// # Errors
///
/// [`IrError::Invalid`] if `size` has no subject, fewer than two sentences or words, or no channel; else
/// [`IrError`] if anything cannot be written or published.
///
/// # Examples
///
/// ```
/// use the_ir::EventKind;
/// use the_view::testing::{CohortSize, cohort};
/// use the_view::{Epoch, View};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// let size = CohortSize { subjects: 2, sentences: 4, words: 3, channels: 2 };
/// cohort(&store, "cohort", size)?;
///
/// let view = View::open(&store, "cohort")?;
/// let sentences = view.epochs(&Epoch::new(EventKind::Sentence, CohortSize::STREAM))?;
/// assert_eq!(sentences.len(), size.recordings() * size.sentences);
///
/// // Each recording's second sentence has ten NaN rows on both channels.
/// let nan = view.nan(CohortSize::STREAM)?;
/// assert!(nan.reports().iter().all(|report| report.nan == 10 * 2));
/// # Ok(())
/// # }
/// ```
pub fn cohort(store: &Store, id: &str, size: CohortSize) -> Result<Key, IrError> {
  if size.subjects == 0 || size.sentences < 2 || size.words < 2 || size.channels == 0 {
    return Err(IrError::invalid(
      store.root(),
      format!("a cohort needs a subject, two sentences, two words and a channel, not {size:?}"),
    ));
  }

  // The fixtures take their id as text; it is checked once here, so a bad one fails the fixture, not a panic.
  let id = &DatasetId::try_from(id)?;

  let ids = (1..=size.subjects)
    .flat_map(|subject| CohortSize::TASKS.map(|task| self::id(id, &format!("P{subject:06}"), task)))
    .collect();

  publish_as(
    store,
    card(id, Paradigm::NaturalReading),
    ids,
    SignalForm::Segmented,
    &[],
    Some(&size.variant()),
    |ordinal, writer| {
      let eeg = writer.add_stream(
        CohortSize::STREAM,
        StreamKind::Neural,
        CohortSize::RATE_HZ,
        "synthetic",
        montage("E", size.channels, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let task = ordinal % CohortSize::TASKS.len();
      let rows = size.sentence_rows();

      // One sentence's samples at a time: the buffer is filled again for the next, so a recording of any length is
      // written with one sentence held.
      let mut values = vec![0.0_f32; rows * size.channels];

      for position in 0..size.sentences {
        let first = position * rows;

        for (row, samples) in values.chunks_exact_mut(size.channels).enumerate() {
          let missing = CohortSize::has_nan(position) && CohortSize::NAN_ROWS.contains(&row);

          for (channel, value) in samples.iter_mut().enumerate() {
            *value = if missing {
              f32::NAN
            } else {
              CohortSize::sample(ordinal, first + row, channel)
            };
          }
        }

        let span = writer.append_span(eeg, &values, None)?;
        let stimulus = size.stimulus(task, position);
        let presented = writer.text(Level::Sentence, &size.text(stimulus))?;

        let sentence = writer.add_event(Event {
          text: Some(presented),
          ..Event::new(EventKind::Sentence)
        })?;

        writer.add_extent(sentence, eeg, span, 0, rows as u64)?;

        for word in 0..size.words {
          let text = writer.text(Level::Word, &CohortSize::word(stimulus, word))?;

          // As the IR has it: a word event's text is the sentence presented, its word the word.
          let word_event = writer.add_event(Event {
            parent: Some(sentence),
            text: Some(presented),
            word_index: u32::try_from(word).ok(),
            word: Some(text),
            ..Event::new(EventKind::Word)
          })?;

          for fixation in 0..CohortSize::fixations_on(word) {
            let event = writer.add_event(Event {
              parent: Some(word_event),
              word: Some(text),
              ordinal: u32::try_from(fixation).unwrap_or(u32::MAX),
              ..Event::new(EventKind::Fixation)
            })?;

            let (onset, duration) = CohortSize::fixation(word, fixation);
            writer.add_extent(event, eeg, span, onset as u64, duration as u64)?;
          }
        }
      }

      Ok(())
    },
  )
}
