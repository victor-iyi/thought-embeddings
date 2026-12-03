//! The `reading` fixture: sentences of fixated words over segmented EEG and gaze, with one fixation whose EEG
//! lies in another sentence's buffer.

use the_ir::{
  ChannelKind, ChannelStatus, DatasetId, Event, EventKind, FeatureSpec, IrError, Level, Paradigm, SignalForm,
  StreamKind, Unit,
};
use the_store::{Key, Store};

use crate::testing::SENTENCES;
use crate::testing::build::{Cap, card, id, montage, publish, samples};

/// The two subjects of [`reading`] and its twins.
const PAIR: [&str; 2] = ["R01", "R02"];

/// How a sentence's words are read: in the order written, or with one regression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Order {
  /// Word by word, each word's event written in word index order.
  Straight,
  /// The second sentence's word 2 is skipped, word 3 read, then word 2: each word is fixated in the slot it is read
  /// in, and its event is written when it is first read, as a source that lists words in reading order would.
  Regression,
}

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
  reading_on(store, id, Cap::Bare, None, &PAIR, (Order::Straight, 1), &SENTENCES)
}

/// [`reading`] with four subjects (`R01` to `R04`) instead of two, enough for a fold, and one regression in the
/// second sentence.
///
/// There, word 2 is skipped, word 3 read, and then word 2: word 3's fixations take word 2's slot in time and word
/// 2's take word 3's, and word 3's event is written before word 2's. Epochs follow their word's event, so inside that
/// sentence the epochs table holds word 3's fixations before word 2's, and only a sort by (word index, ordinal) puts
/// them back in word order.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn reading_cohort(store: &Store, id: &str) -> Result<Key, IrError> {
  reading_on(
    store,
    id,
    Cap::Bare,
    None,
    &["R01", "R02", "R03", "R04"],
    (Order::Regression, 1),
    &SENTENCES,
  )
}

/// [`reading`] with every EEG channel placed (a template on a golden-angle spiral over a 9 cm half sphere): the same
/// recordings, sample for sample, with channel positions.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn cap_reading(store: &Store, id: &str) -> Result<Key, IrError> {
  reading_on(store, id, Cap::Spiral, None, &PAIR, (Order::Straight, 1), &SENTENCES)
}

/// [`reading_cohort`] with every EEG channel placed, as in [`cap_reading`], and [`SENTENCES`] read `repeats` times
/// over by each subject: four readers of fixated words with positions, enough for a fold of a model that reads a
/// montage, with as many readings per subject as a test needs.
///
/// Each pass reads the sentences in order, with the regression in every second sentence; each reading has its own
/// samples. The fixation whose EEG starts in another sentence's buffer is the first pass's, as in [`reading`].
/// `repeats = 1` gives [`reading_cohort`]'s recordings, sample for sample, with positions; 0 is taken as 1.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn cap_reading_cohort(store: &Store, id: &str, repeats: usize) -> Result<Key, IrError> {
  reading_on(
    store,
    id,
    Cap::Spiral,
    None,
    &["R01", "R02", "R03", "R04"],
    (Order::Regression, repeats.max(1)),
    &SENTENCES,
  )
}

/// [`cap_reading_cohort`] reading `sentences` in place of [`SENTENCES`]: four positioned readers, each sentence
/// `repeats` times over. At least three sentences, the second of four words or more (it carries the regression).
/// Sentences that share words give a held-out sentence words its training readings also read.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
///
/// # Examples
///
/// ```
/// use the_store::Store;
/// use the_view::{View, testing};
///
/// let root = testing::tempdir()?;
/// let store = Store::open(root.path())?;
/// testing::cap_reading_cohort_of(&store, "shared", 1, &["the cat sat", "a dog ran far away", "the dog sat"])?;
///
/// assert_eq!(View::open(&store, "shared")?.dataset().index().subjects.len(), 4);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn cap_reading_cohort_of(store: &Store, id: &str, repeats: usize, sentences: &[&str]) -> Result<Key, IrError> {
  if sentences.len() < 3 || sentences[1].split(' ').count() < 4 {
    return Err(IrError::invalid(
      id,
      format!(
        "{} sentences: the fixture needs three or more, the second of four words or more",
        sentences.len()
      ),
    ));
  }

  reading_on(
    store,
    id,
    Cap::Spiral,
    None,
    &["R01", "R02", "R03", "R04"],
    (Order::Regression, repeats.max(1)),
    sentences,
  )
}

/// [`cap_reading`] with EEG channel `E3` marked bad in the second recording (`R02`) only.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn bad_channel(store: &Store, id: &str) -> Result<Key, IrError> {
  reading_on(
    store,
    id,
    Cap::Spiral,
    Some((1, 2)),
    &PAIR,
    (Order::Straight, 1),
    &SENTENCES,
  )
}

/// [`reading`] on the montage `cap` says, read by `subjects` in `order`, every sentence `repeats` times over, with the
/// EEG channel `bad.1` of the recording with ordinal `bad.0` marked bad when `bad` is given.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
fn reading_on(
  store: &Store,
  id: &str,
  cap: Cap,
  bad: Option<(usize, usize)>,
  subjects: &[&str],
  (order, repeats): (Order, usize),
  sentences: &[&str],
) -> Result<Key, IrError> {
  const EEG: usize = 8;
  const GAZE: usize = 4;

  // The fixtures take their id as text; it is checked once here, so a bad one fails the fixture, not a panic.
  let id = &DatasetId::try_from(id)?;

  let ids = subjects.iter().map(|subject| self::id(id, subject, "read")).collect();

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
      let mut channels = cap.montage("E", EEG, ChannelKind::Eeg, Unit::Microvolt);

      if let Some((recording, channel)) = bad
        && recording == ordinal
      {
        channels.channels[channel].status = ChannelStatus::Bad;
      }

      let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "synthetic", channels)?;

      let gaze = writer.add_stream(
        "gaze",
        StreamKind::Gaze,
        500.0,
        "synthetic",
        montage("G", GAZE, ChannelKind::GazeX, Unit::Pixel),
      )?;

      let mut first = 0;
      let (mut eeg_spans, mut gaze_spans, mut first_words) = (Vec::new(), Vec::new(), Vec::new());

      for (s, sentence) in (0..repeats).flat_map(|_| sentences.iter().enumerate()) {
        let words: Vec<&str> = sentence.split(' ').collect();
        let rows = 50 + 200 * words.len();
        let eeg_span = writer.append_span(eeg, &samples(ordinal, first, rows, EEG), None)?;
        let gaze_span = writer.append_span(gaze, &samples(ordinal + 5, first, rows, GAZE), None)?;

        first += rows;
        eeg_spans.push(eeg_span);
        gaze_spans.push(gaze_span);

        let presented = writer.text(Level::Sentence, sentence)?;

        let parent = writer.add_event(Event {
          text: Some(presented),
          ..Event::new(EventKind::Sentence)
        })?;

        writer.add_extent(parent, eeg, eeg_span, 0, rows as u64)?;

        // The word read in each slot, in time order: a regression swaps words 2 and 3 of the second sentence.
        let mut read: Vec<usize> = (0..words.len()).collect();

        if order == Order::Regression && s == 1 {
          read.swap(2, 3);
        }

        for (slot, &w) in read.iter().enumerate() {
          let word = words[w];
          let text = writer.text(Level::Word, word)?;

          // As the IR has it: a word event's text is the sentence presented, its word the word.
          let word_event = writer.add_event(Event {
            parent: Some(parent),
            text: Some(presented),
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

            let onset = (50 + 200 * slot + 60 * f) as u64;
            let duration = if f == 0 { 40 } else { 50 };
            writer.add_extent(fixation, eeg, eeg_span, onset, duration)?;
            writer.add_extent(fixation, gaze, gaze_span, onset, duration)?;
          }
        }
      }

      // As a source may store a fixation's EEG in a neighbouring sentence's buffer: one more fixation, of the first
      // pass's last sentence's first word, written last, its gaze in its own buffer and its EEG in the previous
      // sentence's.
      let (word, text) = first_words[2];

      let fixation = writer.add_event(Event {
        parent: Some(word),
        word: Some(text),
        ..Event::new(EventKind::Fixation)
      })?;

      writer.add_extent(fixation, eeg, eeg_spans[1], 10, 40)?;
      writer.add_extent(fixation, gaze, gaze_spans[2], 50, 40)?;
      writer.set_feature(word, 0, 1.0)?;

      // Its EEG goes on in a span of its own, right after the last reading's samples (rows 2,150..2,180 of the part
      // when the sentences are read once), which nothing judges: an anchor whose head lies in another event's
      // samples and whose tail cannot be checked.
      let tail = writer.append_span(eeg, &samples(ordinal, first, 30, EEG), None)?;
      writer.add_extent(fixation, eeg, tail, 0, 30)?;

      Ok(())
    },
  )
}
