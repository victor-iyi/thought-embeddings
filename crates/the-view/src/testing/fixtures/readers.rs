//! The `readers` fixtures: six subjects in two tasks with shared and near-duplicate stimuli, and the variants
//! the splits are tested on.

use the_ir::{
  ChannelKind, DatasetId, Event, EventKind, IrError, Level, Paradigm, RecordingId, SignalForm, StreamKind, Unit,
};
use the_store::{Key, Store};

use crate::testing::build::{Cap, card, id, publish, samples};
use crate::testing::{STIMULI, TWINS};

/// Builds and pins dataset `id`: six subjects in two tasks with shared and near-duplicate stimuli.
///
/// Subjects S1 to S6 are each in tasks `read` ([`STIMULI`] 0..4) and `listen` (2..6), and there is one aggregate
/// `read` recording (subject `grand`). Each recording has one continuous 4-channel EEG span at 250 Hz and one
/// sentence event of 100 rows per stimulus. S1's `read` recording has one more sentence, without text. S2's `listen`
/// recording has one more, of stimulus 5, without samples.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(store, id, Shape::default())
}

/// [`readers`] with every EEG channel placed (a template on a golden-angle spiral over a 9 cm half sphere): the same
/// recordings, sample for sample, with channel positions.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn cap_readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(
    store,
    id,
    Shape {
      cap: Cap::Spiral,
      ..Shape::default()
    },
  )
}

/// [`readers`] without S6's `listen` recording: a subject that never did one task.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn partial_readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(
    store,
    id,
    Shape {
      partial: true,
      ..Shape::default()
    },
  )
}

/// [`readers`] lowered again with every sentence one row later, in a span one row longer: other extents, the same
/// units with samples.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn shifted_readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(
    store,
    id,
    Shape {
      shift: 1,
      ..Shape::default()
    },
  )
}

/// [`readers`] with S1 to S3 also reading [`TWINS`] 0 and S4 to S6 [`TWINS`] 1 (texts equal only once normalised,
/// sharing no word), and S7, whose `read` recording has its sentences but no samples.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn odd_readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(
    store,
    id,
    Shape {
      odd: true,
      ..Shape::default()
    },
  )
}

/// [`readers`] with S8, whose one recording (task `read`) holds one sentence, of [`STIMULI`] 0.
///
/// A fold that holds that stimulus out, or its near-duplicate ([`STIMULI`] 1), leaves S8 no unit to train or
/// validate on.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
pub fn sparse_readers(store: &Store, id: &str) -> Result<Key, IrError> {
  readers_shaped(
    store,
    id,
    Shape {
      sparse: true,
      ..Shape::default()
    },
  )
}

/// How a [`readers`] variant differs.
#[derive(Debug, Clone, Copy, Default)]
struct Shape {
  /// Whether S6's `listen` recording is left out.
  partial: bool,
  /// Rows every sentence starts later.
  shift: usize,
  /// Whether [`odd_readers`]' additions are made.
  odd: bool,
  /// Whether [`sparse_readers`]' subject is added.
  sparse: bool,
  /// Whether the channels have positions.
  cap: Cap,
}

/// [`readers`] with what `shape` leaves out, moves or adds; the default shape is [`readers`] itself.
///
/// # Errors
///
/// [`IrError`] if anything cannot be written or published.
fn readers_shaped(store: &Store, id: &str, shape: Shape) -> Result<Key, IrError> {
  const CHANNELS: usize = 4;

  // The fixtures take their id as text; it is checked once here, so a bad one fails the fixture, not a panic.
  let id = &DatasetId::try_from(id)?;

  let mut ids: Vec<RecordingId> = (1..=6)
    .flat_map(|n| ["read", "listen"].map(|task| self::id(id, &format!("S{n}"), task)))
    .filter(|r| !(shape.partial && r.subject == "S6" && r.task == "listen"))
    .collect();

  if shape.odd {
    ids.push(self::id(id, "S7", "read"));
  }

  if shape.sparse {
    ids.push(self::id(id, "S8", "read"));
  }

  ids.push(RecordingId {
    aggregate: true,
    ..self::id(id, "grand", "read")
  });

  let tasks: Vec<(String, String)> = ids
    .iter()
    .map(|r| (r.task.to_string(), r.subject.to_string()))
    .collect();

  publish(
    store,
    card(id, Paradigm::NaturalReading),
    ids,
    SignalForm::Continuous,
    &[],
    move |ordinal, writer| {
      let eeg = writer.add_stream(
        "eeg",
        StreamKind::Neural,
        250.0,
        "synthetic",
        shape.cap.montage("E", CHANNELS, ChannelKind::Eeg, Unit::Microvolt),
      )?;

      let (task, subject) = &tasks[ordinal];

      let mut stimuli: Vec<&str> = match (task.as_str(), subject.as_str()) {
        ("read", "S8") => STIMULI[..1].to_vec(),
        ("read", _) => STIMULI[..4].to_vec(),
        _ => STIMULI[2..].to_vec(),
      };

      if shape.odd && task == "read" && subject != "S7" {
        stimuli.push(TWINS[usize::from(subject.as_str() > "S3")]);
      }

      let extra = usize::from(task == "read" && subject == "S1");

      let span = writer.append_span(
        eeg,
        &samples(ordinal % 12, 0, 100 * (stimuli.len() + extra) + shape.shift, CHANNELS),
        Some(0),
      )?;

      for (s, stimulus) in stimuli.iter().enumerate() {
        let text = writer.text(Level::Sentence, stimulus)?;

        let sentence = writer.add_event(Event {
          text: Some(text),
          ..Event::new(EventKind::Sentence)
        })?;

        if subject != "S7" {
          writer.add_extent(sentence, eeg, span, (s * 100 + shape.shift) as u64, 100)?;
        }
      }

      if extra == 1 {
        let sentence = writer.add_event(Event::new(EventKind::Sentence))?;
        writer.add_extent(sentence, eeg, span, (stimuli.len() * 100 + shape.shift) as u64, 100)?;
      }

      if task == "listen" && subject == "S2" {
        // Presented again, but recorded without samples: a unit no fold can use.
        let text = writer.text(Level::Sentence, STIMULI[5])?;

        writer.add_event(Event {
          text: Some(text),
          ..Event::new(EventKind::Sentence)
        })?;
      }

      Ok(())
    },
  )
}
