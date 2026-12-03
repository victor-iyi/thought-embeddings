//! The `listening` fixture: sentences heard word by word, each word an onset the source time-locked, over one
//! continuous EEG stream with an EOG channel.

use the_ir::{ChannelKind, DatasetId, Event, EventKind, IrError, Level, Paradigm, SignalForm, StreamKind, Unit};
use the_store::{Key, Store};

use crate::testing::SENTENCES;
use crate::testing::build::{card, id, montage, publish, samples};

/// The four subjects of [`listening`]: enough for a split.
const LISTENERS: [&str; 4] = ["L01", "L02", "L03", "L04"];

/// Rows between two word onsets of [`listening`].
pub const ONSET_ROWS: usize = 50;

/// Builds and pins dataset `id`: sentences heard word by word over continuous EEG.
///
/// Four subjects (L01 to L04) each hear [`SENTENCES`] in task `listen`, one continuous stream `eeg` at 250 Hz of
/// four EEG channels and one EOG channel (`O1`, the last), each sentence a span of its own. A sentence's extent is its
/// span; word `w` is a word onset (parent: the sentence; text: the sentence heard; its word and word index) whose
/// extent is one row, `10 + ONSET_ROWS w` rows into the span. There are no words, fixations or gaze.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, View, testing};
///
/// let root = testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::listening(&store, "listening")?;
///
/// // Each subject hears 3 + 5 + 2 words: one epoch per word onset.
/// let view = View::open(&store, "listening")?;
/// let words = view.epochs(&Epoch::new(EventKind::WordOnset, "eeg").onset(0, 40_000_000))?;
/// assert_eq!(words.len(), 4 * 10);
/// # Ok(())
/// # }
/// ```
pub fn listening(store: &Store, id: &str) -> Result<Key, IrError> {
  const EEG: usize = 4;

  let id = &DatasetId::try_from(id)?;
  let ids = LISTENERS
    .iter()
    .map(|subject| self::id(id, subject, "listen"))
    .collect();

  publish(
    store,
    card(id, Paradigm::Listening),
    ids,
    SignalForm::Continuous,
    &[],
    |ordinal, writer| {
      let mut channels = montage("E", EEG, ChannelKind::Eeg, Unit::Microvolt);
      channels
        .channels
        .extend(montage("O", 1, ChannelKind::Eog, Unit::Microvolt).channels);

      let eeg = writer.add_stream("eeg", StreamKind::Neural, 250.0, "synthetic", channels)?;
      let mut first = 0;

      for sentence in SENTENCES {
        let words: Vec<&str> = sentence.split(' ').collect();
        let rows = 20 + ONSET_ROWS * words.len();
        let span = writer.append_span(eeg, &samples(ordinal, first, rows, EEG + 1), None)?;
        let presented = writer.text(Level::Sentence, sentence)?;

        first += rows;

        let parent = writer.add_event(Event {
          text: Some(presented),
          ..Event::new(EventKind::Sentence)
        })?;

        writer.add_extent(parent, eeg, span, 0, rows as u64)?;

        for (w, word) in words.iter().enumerate() {
          let text = writer.text(Level::Word, word)?;

          // As the IR has it: a word onset's text is the sentence heard, its word the word.
          let onset = writer.add_event(Event {
            parent: Some(parent),
            text: Some(presented),
            word_index: u32::try_from(w).ok(),
            word: Some(text),
            ..Event::new(EventKind::WordOnset)
          })?;

          writer.add_extent(onset, eeg, span, (10 + ONSET_ROWS * w) as u64, 1)?;
        }
      }

      Ok(())
    },
  )
}
