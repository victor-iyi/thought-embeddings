//! Small synthetic recordings and the pieces they are made of, for tests, doctests and examples.
//!
//! Everything here is made up and tiny, shaped like no real dataset in particular: a subject reading one sentence
//! with EEG and gaze ([`reading`]), a cued trial ([`trial`], [`one_trial`]), and the identity, provenance, montages,
//! card and feature they use. The module is compiled only with the `testing` feature.
//!
//! ```
//! use the_ir::{Capability, DatasetBuilder, Recording};
//! use the_store::Key;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let (recording_dir, dataset_dir) = (tempfile::tempdir()?, tempfile::tempdir()?);
//! the_ir::testing::reading(recording_dir.path(), "S1", "Hello world", true)?;
//! let recording = Recording::open(recording_dir.path())?;
//! assert_eq!(recording.meta().counts.events["fixation"], 2);
//!
//! let mut builder = DatasetBuilder::new(the_ir::testing::card());
//! builder.add(Key::from_bytes([1; 32]), &recording)?;
//! let (index, _) = builder.finish(dataset_dir.path(), false, "synthetic")?;
//! assert!(index.has(Capability::NeuralFixation) && index.has(Capability::GazeFeatures));
//! # Ok(())
//! # }
//! ```

use std::path::Path;

use crate::{
  Access, Channel, ChannelKind, DatasetCard, DatasetId, Event, EventKind, FeatureSpec, Frame, IrError, Level, Modality,
  Montage, Omission, Paradigm, PositionsProvenance, Provenance, Recording, RecordingId, RecordingWriter, SignalForm,
  StreamId, StreamKind, SubjectId, TaskId, Unit,
};

/// The id of the dataset every fixture here belongs to.
pub const DEMO: DatasetId = DatasetId::from_static("demo");

/// The identity of a `demo` recording of `subject` doing `task`.
#[must_use]
pub fn id(subject: &str, task: &str) -> RecordingId {
  RecordingId::new(DEMO, SubjectId::new(subject), TaskId::new(task))
}

/// A provenance with one counted (empty) omission.
#[must_use]
pub fn provenance() -> Provenance {
  Provenance {
    omissions: vec![Omission {
      count: 0,
      what: "nothing".to_owned(),
    }],
    ..Provenance::new("test", 1, "memory")
  }
}

/// An EEG montage of `channels` channels called `E0`, `E1`, ..., with template positions when `positions` is set.
#[must_use]
pub fn eeg(channels: usize, positions: bool) -> Montage {
  let montage = Montage {
    reference: Some("Cz".to_owned()),
    ..Montage::new(
      "test cap",
      (0..channels)
        .map(|c| {
          let channel = Channel::new(format!("E{c}"), ChannelKind::Eeg, Unit::Microvolt);

          if positions {
            channel.at([0.0, 0.0, 0.09])
          } else {
            channel
          }
        })
        .collect(),
    )
  };

  if positions {
    montage.positioned(Frame::HeadMetres, PositionsProvenance::Template, "test")
  } else {
    Montage {
      positions_source: "test".to_owned(),
      ..montage
    }
  }
}

/// A two-channel gaze montage (`x` and `y`, in pixels) without positions.
#[must_use]
pub fn gaze() -> Montage {
  Montage::new(
    "eye",
    [("x", ChannelKind::GazeX), ("y", ChannelKind::GazeY)]
      .map(|(name, kind)| Channel::new(name, kind, Unit::Pixel))
      .into(),
  )
}

/// The card of the `demo` dataset.
#[must_use]
pub fn card() -> DatasetCard {
  DatasetCard {
    id: DEMO,
    name: "Demo".to_owned(),
    version: "1".to_owned(),
    modality: Modality::Eeg,
    paradigm: Paradigm::NaturalReading,
    languages: vec!["en".to_owned()],
    citation: "none".to_owned(),
    doi: None,
    license: "CC0".to_owned(),
    access: Access::Open,
    url: "https://example.org".to_owned(),
    preprocessing: vec![],
    adapter: "test".to_owned(),
    adapter_version: 1,
  }
}

/// `TRT`, total reading time in milliseconds: a word-level feature.
#[must_use]
pub fn trt() -> FeatureSpec {
  FeatureSpec {
    name: "TRT".to_owned(),
    event: EventKind::Word,
    unit: "ms".to_owned(),
    description: "total reading time".to_owned(),
  }
}

/// A writer in `dir` for subject `S1` doing task `T`, with the [`trt`] feature declared and no stream yet.
///
/// See the [`RecordingWriter::set_feature`] example.
///
/// # Errors
///
/// As [`RecordingWriter::create`].
pub fn writer(dir: &Path) -> Result<RecordingWriter, IrError> {
  RecordingWriter::create(dir, id("S1", "T"), SignalForm::Continuous, provenance(), vec![trt()])
}

/// [`writer`] with one stream added: `eeg`, neural, two channels with positions, at 500 Hz.
///
/// See the [`RecordingWriter::append_span`] example.
///
/// # Errors
///
/// As [`RecordingWriter::create`] and [`RecordingWriter::add_stream`].
pub fn writer_with_eeg(dir: &Path) -> Result<(RecordingWriter, StreamId), IrError> {
  let mut writer = writer(dir)?;
  let stream = writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", eeg(2, true))?;

  Ok((writer, stream))
}

/// Writes a reading recording of `subject` into `dir`, task `NR`.
///
/// It holds one sentence event over ten rows of EEG (three channels, sample `v` of the part is the value `v`), one
/// word event per word of `sentence` with a [`trt`] value of 100 ms times its position, and two fixations on the
/// second word, each with three rows of EEG and three of gaze (two channels). The EEG montage has positions when
/// `positions` is set.
///
/// See the [module](self) example.
///
/// # Errors
///
/// As the [`RecordingWriter`] methods; none is expected for a sentence of at least one word.
pub fn reading(dir: &Path, subject: &str, sentence: &str, positions: bool) -> Result<(), IrError> {
  let mut writer = RecordingWriter::create(
    dir,
    id(subject, "NR"),
    SignalForm::Continuous,
    provenance(),
    vec![trt()],
  )?;

  let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "declared", eeg(3, positions))?;
  let gaze = writer.add_stream("gaze", StreamKind::Gaze, 500.0, "declared", gaze())?;
  let samples: Vec<f32> = (0..3 * 10_u8).map(f32::from).collect();
  let eeg_span = writer.append_span(eeg, &samples, None)?;
  let gaze_span = writer.append_span(gaze, &[1.0; 2 * 10], Some(5_000))?;

  let text = writer.text(Level::Sentence, sentence)?;

  let root = writer.add_event(Event {
    text: Some(text),
    ..Event::new(EventKind::Sentence)
  })?;

  writer.add_extent(root, eeg, eeg_span, 0, 10)?;

  for (index, word) in (0_u16..).zip(sentence.split_whitespace()) {
    let word_id = writer.text(Level::Word, word)?;

    let word_event = writer.add_event(Event {
      parent: Some(root),
      text: Some(text),
      word_index: Some(u32::from(index)),
      word: Some(word_id),
      ..Event::new(EventKind::Word)
    })?;

    writer.set_feature(word_event, 0, 100.0 * (f32::from(index) + 1.0))?;

    if index == 1 {
      for ordinal in 0..2 {
        let fixation = writer.add_event(Event {
          parent: Some(word_event),
          text: Some(text),
          word_index: Some(1),
          word: Some(word_id),
          ordinal,
          ..Event::new(EventKind::Fixation)
        })?;

        writer.add_extent(fixation, eeg, eeg_span, 2 + u64::from(ordinal) * 4, 3)?;
        writer.add_extent(fixation, gaze, gaze_span, 2, 3)?;
      }
    }
  }

  writer.finish()?;

  Ok(())
}

/// Writes a recording of `subject` doing `task` into `dir`: one labelled trial and one word onset.
///
/// The trial is labelled `label` and covers the four rows of a stream of `stream_kind`. The word onset has no text
/// and covers the second row. The stream is `gaze` (two channels, 60 Hz) for [`StreamKind::Gaze`], and `eeg` (two
/// channels with positions, 250 Hz) for any other kind.
///
/// See the [`DatasetBuilder`](crate::DatasetBuilder) example.
///
/// # Errors
///
/// As the [`RecordingWriter`] methods; none is expected.
pub fn trial(dir: &Path, subject: &str, task: &str, label: &str, stream_kind: StreamKind) -> Result<(), IrError> {
  let mut writer = RecordingWriter::create(dir, id(subject, task), SignalForm::Continuous, provenance(), vec![])?;

  let stream = match stream_kind {
    StreamKind::Gaze => writer.add_stream("gaze", stream_kind, 60.0, "test", gaze())?,
    _ => writer.add_stream("eeg", stream_kind, 250.0, "test", eeg(2, true))?,
  };

  let span = writer.append_span(stream, &[0.0; 2 * 4], None)?;
  let text = writer.text(Level::Label, label)?;

  let event = writer.add_event(Event {
    text: Some(text),
    ..Event::new(EventKind::Trial)
  })?;

  writer.add_extent(event, stream, span, 0, 4)?;

  let onset = writer.add_event(Event::new(EventKind::WordOnset))?;
  writer.add_extent(onset, stream, span, 1, 1)?;
  writer.finish()?;

  Ok(())
}

/// Writes the smallest recording worth reading into `dir` and opens it.
///
/// Subject `S1`, task `T`, no features. One stream, `eeg`: two channels at 500 Hz, one span of three rows
/// (`[0.0, 0.1]`, `[1.0, 1.1]`, `[2.0, 2.1]`) starting at 0 ns. One event: a trial labelled `house` over rows 1..3.
///
/// # Errors
///
/// As the [`RecordingWriter`] methods and [`Recording::open`]; none is expected.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let dir = tempfile::tempdir()?;
/// let recording = the_ir::testing::one_trial(dir.path())?;
/// assert_eq!(recording.span_samples(0, 0)?, [0.0, 0.1, 1.0, 1.1, 2.0, 2.1]);
/// // Event 0, stream 0, span 0, from row 1, 2 rows.
/// assert_eq!(recording.extents()?, [[0, 0, 0, 1, 2]]);
/// assert_eq!(recording.extent_samples(&recording.extents()?[0])?, [1.0, 1.1, 2.0, 2.1]);
/// # Ok(())
/// # }
/// ```
pub fn one_trial(dir: &Path) -> Result<Recording, IrError> {
  let mut writer = RecordingWriter::create(dir, id("S1", "T"), SignalForm::Continuous, provenance(), vec![])?;
  let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "header", eeg(2, false))?;
  let span = writer.append_span(eeg, &[0.0, 0.1, 1.0, 1.1, 2.0, 2.1], Some(0))?;
  let house = writer.text(Level::Label, "house")?;

  let trial = writer.add_event(Event {
    text: Some(house),
    ..Event::new(EventKind::Trial)
  })?;

  writer.add_extent(trial, eeg, span, 1, 2)?;
  writer.finish()?;

  Recording::open(dir)
}
