//! The synthetic recording the suite writes and reads.
//!
//! It has the shape of someone reading sentences: a neural stream and a gaze stream, with one span of each per
//! sentence. A sentence is one event over its whole span. Under it sits one event per word, with two features, and
//! under each word one fixation with an extent in both streams. The samples and the texts are made before any clock
//! starts, so a benchmark that writes a recording measures the writer and nothing else.

use std::path::Path;

use the::ir::{
  Channel, ChannelKind, ChannelStatus, DatasetCard, Event, EventKind, FeatureSpec, IrError, Level, Montage,
  RecordingId, RecordingMeta, RecordingWriter, SignalForm, StreamKind, Timing, Unit,
};
use the::store::FileEntry;

use crate::suites::script::Script;
use crate::suites::signal::signal;
use crate::suites::synthetic::{self, cap, provenance};

/// The dataset every synthetic recording belongs to.
pub(super) const DATASET: &str = "bench";

/// The name of the neural stream.
pub(super) const NEURAL: &str = "eeg";

/// The name of the gaze stream.
const GAZE: &str = "gaze";

/// Channels of the gaze stream: where the eye is, across and down.
const GAZE_CHANNELS: usize = 2;

/// Samples per second of both streams.
const RATE_HZ: f64 = 500.0;

/// Nanoseconds from one row to the next at [`RATE_HZ`].
const ROW_NS: i64 = 2_000_000;

/// The size of a synthetic recording.
#[derive(Clone, Copy, Debug)]
pub(super) struct Shape {
  /// Sentences: one span of each stream and one sentence event each.
  pub(super) sentences: usize,
  /// Words in each sentence: one word event and one fixation each.
  pub(super) words: usize,
  /// Rows of a stream that one fixation covers; a sentence's span holds one such run per word.
  pub(super) fixation_rows: usize,
  /// Channels of the neural stream.
  pub(super) channels: usize,
}

impl Shape {
  /// Rows of each stream in one sentence's span.
  pub(super) fn sentence_rows(self) -> usize {
    self.words * self.fixation_rows
  }

  /// Spans: one per sentence in each of the two streams.
  pub(super) fn spans(self) -> usize {
    2 * self.sentences
  }

  /// Events: each sentence, its words and their fixations.
  pub(super) fn events(self) -> usize {
    self.sentences * (1 + 2 * self.words)
  }

  /// Extents: each sentence's and each fixation's, in each of the two streams.
  pub(super) fn extents(self) -> usize {
    2 * self.sentences * (1 + self.words)
  }

  /// Epochs of the neural stream: one extent per sentence and one per fixation.
  pub(super) fn epochs(self) -> usize {
    self.sentences * (1 + self.words)
  }

  /// Bytes of the samples of both streams.
  pub(super) fn sample_bytes(self) -> u64 {
    (self.sentences * self.sentence_rows() * (self.channels + GAZE_CHANNELS) * size_of::<f32>()) as u64
  }

  // A sentence's epoch covers its whole span, and its fixations cover that span once more between them.
  /// Bytes of the neural samples that the epochs cover, counting a sample once for every epoch it is in.
  pub(super) fn epoch_bytes(self) -> u64 {
    (2 * self.sentences * self.sentence_rows() * self.channels * size_of::<f32>()) as u64
  }
}

/// Everything one recording is written from: its shape, what is read, and the samples of both streams.
#[derive(Debug)]
pub(super) struct Fixture {
  /// The recording's size.
  shape: Shape,
  /// What the subject reads.
  script: Script,
  /// The neural samples, time-major: one sentence's rows, and one more row for every further sentence.
  neural: Vec<f32>,
  /// The gaze samples, laid out as the neural ones.
  gaze: Vec<f32>,
}

impl Fixture {
  // Each span is a window of one buffer, one row further on than the span before: no two spans hold the same
  // samples, and no span is copied to be written.
  /// The fixture of a recording of `shape`.
  pub(super) fn new(shape: Shape) -> Self {
    let rows = shape.sentence_rows() + shape.sentences;

    Self {
      shape,
      script: Script::new(shape.sentences, shape.words),
      neural: signal(rows * shape.channels, 0),
      gaze: signal(rows * GAZE_CHANNELS, 1),
    }
  }

  /// Writes the recording of `subject` into `dir`, as an adapter lowers one: span by span, with each sentence's
  /// events and extents right after its samples.
  ///
  /// # Errors
  ///
  /// Whatever the writer refuses or cannot write.
  pub(super) fn write(&self, dir: &Path, subject: &str) -> Result<(RecordingMeta, Vec<FileEntry>), IrError> {
    let shape = self.shape;
    let rows = shape.sentence_rows();
    let mut writer = RecordingWriter::create(dir, id(subject), SignalForm::Continuous, provenance(), features())?;

    let rate_source = "set by the benchmark";
    let eeg = writer.add_stream(NEURAL, StreamKind::Neural, RATE_HZ, rate_source, cap(shape.channels))?;
    let gaze = writer.add_stream(GAZE, StreamKind::Gaze, RATE_HZ, rate_source, eye())?;

    for (number, sentence) in self.script.sentences().iter().enumerate() {
      let start_ns = i64::try_from(number * rows).ok().map(|row| row * ROW_NS);
      let eeg_span = writer.append_span(eeg, window(&self.neural, shape.channels, number, rows), start_ns)?;
      let gaze_span = writer.append_span(gaze, window(&self.gaze, GAZE_CHANNELS, number, rows), start_ns)?;

      let text = writer.text(Level::Sentence, &sentence.text)?;

      let event = writer.add_event(Event {
        text: Some(text),
        timing: Timing::Trigger,
        ..Event::new(EventKind::Sentence)
      })?;

      writer.add_extent(event, eeg, eeg_span, 0, rows as u64)?;
      writer.add_extent(event, gaze, gaze_span, 0, rows as u64)?;

      for (index, word) in sentence.words.iter().enumerate() {
        let word_text = writer.text(Level::Word, word)?;

        let placed = Event {
          parent: Some(event),
          text: Some(text),
          word_index: u32::try_from(index).ok(),
          word: Some(word_text),
          ..Event::new(EventKind::Word)
        };

        let word_event = writer.add_event(placed)?;

        // Looked at once, for as long as the fixation's rows last.
        writer.set_feature(word_event, 0, 2.0 * small(shape.fixation_rows))?;
        writer.set_feature(word_event, 1, 1.0)?;

        let fixation = writer.add_event(Event {
          kind: EventKind::Fixation,
          parent: Some(word_event),
          timing: Timing::EyeTracker,
          ..placed
        })?;

        let onset = (index * shape.fixation_rows) as u64;

        writer.add_extent(fixation, eeg, eeg_span, onset, shape.fixation_rows as u64)?;
        writer.add_extent(fixation, gaze, gaze_span, onset, shape.fixation_rows as u64)?;
      }
    }

    writer.finish()
  }
}

impl Fixture {
  /// Bytes of the neural samples [`Fixture::write_one_span`] writes.
  pub(super) fn neural_bytes(&self) -> u64 {
    size_of_val(self.neural.as_slice()) as u64
  }

  /// Writes the neural samples of `subject` into `dir` as one continuous span with one event over it: a whole
  /// recording session handed to the writer at once.
  ///
  /// # Errors
  ///
  /// Whatever the writer refuses or cannot write.
  pub(super) fn write_one_span(&self, dir: &Path, subject: &str) -> Result<(RecordingMeta, Vec<FileEntry>), IrError> {
    let channels = self.shape.channels;
    let rows = (self.neural.len() / channels.max(1)) as u64;
    let mut writer = RecordingWriter::create(dir, id(subject), SignalForm::Continuous, provenance(), features())?;

    let eeg = writer.add_stream(
      NEURAL,
      StreamKind::Neural,
      RATE_HZ,
      "set by the benchmark",
      cap(channels),
    )?;
    let span = writer.append_span(eeg, &self.neural, Some(0))?;

    let session = writer.add_event(Event {
      timing: Timing::Trigger,
      ..Event::new(EventKind::Sentence)
    })?;

    writer.add_extent(session, eeg, span, 0, rows)?;

    writer.finish()
  }
}

/// `rows` rows of `channels` values from row `first` of time-major `samples`.
fn window(samples: &[f32], channels: usize, first: usize, rows: usize) -> &[f32] {
  &samples[first * channels..(first + rows) * channels]
}

/// A count below 65,536 as a float, exactly.
fn small(count: usize) -> f32 {
  f32::from(u16::try_from(count).unwrap_or(u16::MAX))
}

/// The identity of `subject`'s recording.
fn id(subject: &str) -> RecordingId {
  RecordingId {
    dataset: const { the::ir::DatasetId::from_static(DATASET) },
    subject: the::ir::SubjectId::new(subject),
    session: None,
    task: the::ir::TaskId::new("reading"),
    run: None,
    aggregate: false,
  }
}

/// The two features of a word: how long it was looked at, and how often.
fn features() -> Vec<FeatureSpec> {
  [
    ("duration", "ms", "time the word was looked at"),
    ("fixations", "count", "fixations on the word"),
  ]
  .map(|(name, unit, description)| FeatureSpec {
    name: name.to_owned(),
    event: EventKind::Word,
    unit: unit.to_owned(),
    description: description.to_owned(),
  })
  .into()
}

/// The two channels of the eye tracker.
fn eye() -> Montage {
  Montage {
    name: "eye tracker".to_owned(),
    frame: None,
    provenance: None,
    positions_source: "none".to_owned(),
    reference: None,
    channels: [("x", ChannelKind::GazeX), ("y", ChannelKind::GazeY)]
      .map(|(name, kind)| Channel {
        name: name.to_owned(),
        kind,
        unit: Unit::Pixel,
        position: None,
        orientation: None,
        status: ChannelStatus::Good,
      })
      .into(),
  }
}

/// The card of the synthetic dataset.
pub(super) fn card() -> DatasetCard {
  synthetic::card(
    const { the::ir::DatasetId::from_static(DATASET) },
    "Benchmark recordings",
  )
}

#[cfg(test)]
mod tests;
