//! The `reading` fixture: sentences of fixated words over segmented EEG and gaze, with one fixation whose EEG
//! lies in another sentence's buffer.

use the_ir::{ChannelKind, Event, EventKind, FeatureSpec, IrError, Level, Paradigm, SignalForm, StreamKind, Unit};
use the_store::{Key, Store};

use crate::testing::SENTENCES;
use crate::testing::build::{card, id, montage, publish, samples};

/// Builds and pins dataset `id`: sentences of fixated words over segmented EEG and gaze.
///
/// Two subjects each read [`SENTENCES`] in task `read`, with one EEG and one gaze span per sentence (segmented,
/// 500 Hz). A sentence's EEG extent is its span. Word `w` of a sentence is fixated `w % 4` times on both streams.
/// Fixation `k` starts 60 x `k` rows after the word's slot and lasts 40 rows for `k = 0`, else 50, so a word's later
/// fixations tie. Feature `fixations` counts a word's fixations. A word's fixations are written last ordinal first,
/// so ordinal order is not event order.
///
/// Last of all (event row 23), the last sentence's first word gets one more fixation. Its gaze is in its own buffer.
/// Its EEG starts (rows 10..50) in the previous sentence's buffer, as a source may store it, and goes on for 30 rows
/// in an EEG span of its own (span 3).
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn reading(store: &Store, id: &str) -> Result<Key, IrError> {
  const EEG: usize = 8;
  const GAZE: usize = 4;

  let ids = ["R01", "R02"]
    .iter()
    .map(|subject| self::id(id, subject, "read"))
    .collect();

  let feature = FeatureSpec {
    name: "fixations".into(),
    event: EventKind::Word,
    unit: "count".into(),
    description: "times the word was fixated".into(),
  };

  publish(
    store,
    card(id, Paradigm::NaturalReading),
    ids,
    SignalForm::Segmented,
    &[feature],
    |ordinal, writer| {
      let eeg = writer.add_stream(
        "eeg",
        StreamKind::Neural,
        500.0,
        "synthetic",
        montage("E", EEG, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let gaze = writer.add_stream(
        "gaze",
        StreamKind::Gaze,
        500.0,
        "synthetic",
        montage("G", GAZE, ChannelKind::GazeX, Unit::Pixel),
      )?;

      let mut first = 0;
      let (mut eeg_spans, mut gaze_spans, mut first_words) = (Vec::new(), Vec::new(), Vec::new());

      for sentence in SENTENCES {
        let words: Vec<&str> = sentence.split(' ').collect();
        let rows = 50 + 200 * words.len();
        let eeg_span = writer.append_span(eeg, &samples(ordinal, first, rows, EEG), None)?;
        let gaze_span = writer.append_span(gaze, &samples(ordinal + 5, first, rows, GAZE), None)?;

        first += rows;
        eeg_spans.push(eeg_span);
        gaze_spans.push(gaze_span);

        let text = writer.text(Level::Sentence, sentence)?;

        let parent = writer.add_event(Event {
          text: Some(text),
          ..Event::new(EventKind::Sentence)
        })?;

        writer.add_extent(parent, eeg, eeg_span, 0, rows as u64)?;

        for (w, word) in words.iter().enumerate() {
          let text = writer.text(Level::Word, word)?;

          let word_event = writer.add_event(Event {
            parent: Some(parent),
            text: Some(text),
            word_index: u32::try_from(w).ok(),
            word: Some(text),
            ..Event::new(EventKind::Word)
          })?;

          if w == 0 {
            first_words.push((word_event, text));
          }

          let fixations = w % 4;
          writer.set_feature(word_event, 0, f32::from(u8::try_from(fixations).unwrap_or(u8::MAX)))?;

          for f in (0..fixations).rev() {
            let fixation = writer.add_event(Event {
              parent: Some(word_event),
              word: Some(text),
              ordinal: u32::try_from(f).unwrap_or(u32::MAX),
              ..Event::new(EventKind::Fixation)
            })?;

            let onset = (50 + 200 * w + 60 * f) as u64;
            let duration = if f == 0 { 40 } else { 50 };
            writer.add_extent(fixation, eeg, eeg_span, onset, duration)?;
            writer.add_extent(fixation, gaze, gaze_span, onset, duration)?;
          }
        }
      }

      // As a source may store a fixation's EEG in a neighbouring sentence's buffer: one more fixation, of the last
      // sentence's first word, written last, its gaze in its own buffer and its EEG in the previous sentence's.
      let (word, text) = first_words[2];

      let fixation = writer.add_event(Event {
        parent: Some(word),
        word: Some(text),
        ..Event::new(EventKind::Fixation)
      })?;

      writer.add_extent(fixation, eeg, eeg_spans[1], 10, 40)?;
      writer.add_extent(fixation, gaze, gaze_spans[2], 50, 40)?;
      writer.set_feature(word, 0, 1.0)?;

      // Its EEG goes on in a span of its own (rows 2,150..2,180 of the part), which nothing judges: an anchor whose
      // head lies in another event's samples and whose tail cannot be checked.
      let tail = writer.append_span(eeg, &samples(ordinal, first, 30, EEG), None)?;
      writer.add_extent(fixation, eeg, tail, 0, 30)?;

      Ok(())
    },
  )
}
