//! Fixtures shared by the integration tests: a small reading recording, montages, a card, and table forgery.

#![allow(dead_code, reason = "each test binary uses a subset of these fixtures")]
#![allow(
  clippy::cast_precision_loss,
  clippy::cast_possible_truncation,
  reason = "sample values here are small counters (below 2^16), exact in f32, and row counts fit any pointer width"
)]

use std::path::Path;

use the_ir::{
  Access, Channel, ChannelKind, ChannelStatus, DatasetCard, Event, EventKind, FeatureSpec, Frame, Level, Modality,
  Montage, Paradigm, PositionsProvenance, Provenance, RecordingId, RecordingWriter, SignalForm, StreamKind, Unit,
};
use the_store::{NpyDtype, NpyWriter};

/// The result type of tests that use `?`.
pub type TestResult = Result<(), Box<dyn std::error::Error>>;

/// The identity of a `demo` recording of `subject` doing `task`.
pub fn id(subject: &str, task: &str) -> RecordingId {
  RecordingId {
    dataset: "demo".to_owned(),
    subject: subject.to_owned(),
    session: None,
    task: task.to_owned(),
    run: None,
    aggregate: false,
  }
}

/// A provenance with one counted (empty) omission.
pub fn provenance() -> Provenance {
  Provenance {
    adapter: "test".to_owned(),
    adapter_version: 1,
    source: "memory".to_owned(),
    omissions: vec![the_ir::Omission {
      count: 0,
      what: "nothing".to_owned(),
    }],
    notes: vec![],
  }
}

/// An EEG montage of `channels` channels, with template positions when `positions` is set.
pub fn eeg(channels: usize, positions: bool) -> Montage {
  Montage {
    name: "test cap".to_owned(),
    frame: positions.then_some(Frame::HeadMetres),
    provenance: positions.then_some(PositionsProvenance::Template),
    positions_source: "test".to_owned(),
    reference: Some("Cz".to_owned()),
    channels: (0..channels)
      .map(|c| Channel {
        name: format!("E{c}"),
        kind: ChannelKind::Eeg,
        unit: Unit::Microvolt,
        position: positions.then_some([0.0, 0.0, 0.09]),
        orientation: None,
        status: ChannelStatus::Good,
      })
      .collect(),
  }
}

/// A two-channel gaze montage without positions.
pub fn gaze() -> Montage {
  Montage {
    name: "eye".to_owned(),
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

/// The card of the `demo` dataset.
pub fn card() -> DatasetCard {
  DatasetCard {
    id: "demo".to_owned(),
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

/// Total reading time, a word-level feature.
pub fn trt() -> FeatureSpec {
  FeatureSpec {
    name: "TRT".to_owned(),
    event: EventKind::Word,
    unit: "ms".to_owned(),
    description: "total reading time".to_owned(),
  }
}

/// A reading recording: one sentence of two words, the second fixated twice, EEG (3 channels) and gaze.
pub fn reading(dir: &Path, subject: &str, sentence: &str, positions: bool) -> Result<(), Box<dyn std::error::Error>> {
  let mut writer = RecordingWriter::create(
    dir,
    id(subject, "NR"),
    SignalForm::Continuous,
    provenance(),
    vec![trt()],
  )?;

  let eeg = writer.add_stream("eeg", StreamKind::Neural, 500.0, "declared", eeg(3, positions))?;
  let gaze = writer.add_stream("gaze", StreamKind::Gaze, 500.0, "declared", gaze())?;
  let samples: Vec<f32> = (0..3 * 10).map(|v| v as f32).collect();
  let eeg_span = writer.append_span(eeg, &samples, None)?;
  let gaze_span = writer.append_span(gaze, &[1.0; 2 * 10], Some(5_000))?;

  let text = writer.text(Level::Sentence, sentence)?;
  let words: Vec<&str> = sentence.split_whitespace().collect();

  let root = writer.add_event(Event {
    text: Some(text),
    ..Event::new(EventKind::Sentence)
  })?;

  writer.add_extent(root, eeg, eeg_span, 0, 10)?;

  for (index, word) in words.iter().enumerate() {
    let word_id = writer.text(Level::Word, word)?;

    let word_event = writer.add_event(Event {
      parent: Some(root),
      text: Some(text),
      word_index: Some(u32::try_from(index)?),
      word: Some(word_id),
      ..Event::new(EventKind::Word)
    })?;

    writer.set_feature(word_event, 0, 100.0 * (index as f32 + 1.0))?;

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

/// Replaces table `name` of the artifact in `dir` with `data` of `shape`, as a tampering hand would.
pub fn forge<T: NpyDtype>(dir: &Path, name: &str, shape: &[u64], data: &[T]) -> TestResult {
  let path = dir.join(name);

  if path.exists() {
    std::fs::remove_file(&path)?;
  }

  NpyWriter::write_array(dir, name, shape, data)?;

  Ok(())
}

/// Rewrites the artifact's `recording.json` (or any JSON file `name`) by replacing `from` with `to`, which must occur.
pub fn edit_json(dir: &Path, name: &str, from: &str, to: &str) -> TestResult {
  let path = dir.join(name);
  let text = std::fs::read_to_string(&path)?;

  if !text.contains(from) {
    return Err(format!("{from:?} is not in {name}").into());
  }

  std::fs::write(&path, text.replace(from, to))?;

  Ok(())
}
