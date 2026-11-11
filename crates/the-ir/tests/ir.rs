//! The IR's promises: what is written reads back exactly, nothing that breaks an invariant is written or read, and
//! capabilities follow from the contents.

#![allow(
  clippy::cast_precision_loss,
  clippy::cast_possible_truncation,
  reason = "sample values here are small counters (below 2^16), exact in f32, and row counts fit any pointer width"
)]

mod common;

use std::collections::{BTreeMap, BTreeSet};

use common::{TestResult, card, eeg, id, provenance, reading};
use proptest::prelude::*;
use the_ir::layout::{self, EVENTS, extent, span};
use the_ir::{
  Capability, DatasetBuilder, Event, EventKind, IrError, Level, Recording, RecordingWriter, SignalForm, StreamKind,
};
use the_store::{Key, NpyWriter};

#[test]
fn a_recording_reads_back_exactly_what_was_written() -> TestResult {
  let dir = tempfile::tempdir()?;
  reading(dir.path(), "S1", "Hello  world", true)?;

  let recording = Recording::open(dir.path())?;
  let meta = recording.meta();

  assert_eq!(meta.ir_version, the_ir::IR_VERSION);
  assert_eq!(meta.streams.len(), 2);
  assert_eq!((meta.streams[0].rows, meta.streams[0].spans), (10, 1));
  assert_eq!(meta.counts.events["fixation"], 2);
  assert_eq!(meta.counts.events["word"], 2);
  assert_eq!(meta.counts.extents, 5);
  assert_eq!(meta.counts.texts["sentence"], 1);
  assert_eq!(recording.spans(1)?[0][span::START_NS], 5_000);
  assert_eq!(recording.spans(0)?[0][span::START_NS], layout::NONE);

  let events = recording.events()?;
  assert_eq!(events[0][layout::event::PARENT], layout::NONE, "the sentence is a root");
  assert!(events.iter().skip(1).all(|row| row[layout::event::PARENT] >= 0));

  let sentence = recording.event_texts()?[0][layout::event_text::TEXT];

  assert_eq!(
    recording.texts().get(the_ir::ContentId(sentence)),
    Some((Level::Sentence, "Hello world")),
    "texts are stored normalised"
  );

  // The second fixation's EEG is rows 6..9 of the span, every channel.
  let eeg_extents: Vec<_> = recording.extents()?.iter().filter(|e| e[extent::STREAM] == 0).collect();
  let second = recording.extent_samples(eeg_extents[2])?;
  let expected: Vec<f32> = (6 * 3..9 * 3).map(|v| v as f32).collect();

  assert_eq!(second, expected.as_slice());

  let features = recording.features()?.ok_or("features")?;
  assert_eq!(features.len(), events.len());
  assert_eq!(features[1], 100.0);
  assert!(features[0].is_nan(), "a sentence event has no TRT");

  Ok(())
}

#[test]
fn the_writer_refuses_what_the_ir_cannot_hold() -> TestResult {
  let dir = tempfile::tempdir()?;

  let mut writer = RecordingWriter::create(
    dir.path(),
    id("S1", "NR"),
    SignalForm::Continuous,
    provenance(),
    vec![common::trt()],
  )?;

  assert!(
    writer
      .add_stream("EEG!", StreamKind::Neural, 500.0, "x", eeg(2, true))
      .is_err()
  );

  assert!(
    writer
      .add_stream("eeg", StreamKind::Neural, 0.0, "x", eeg(2, true))
      .is_err()
  );

  assert!(
    writer
      .add_stream("eeg", StreamKind::Neural, f64::NAN, "x", eeg(2, true))
      .is_err()
  );

  assert!(
    writer
      .add_stream("eeg", StreamKind::Neural, 500.0, "x", eeg(0, true))
      .is_err()
  );

  let stream = writer.add_stream("eeg", StreamKind::Neural, 500.0, "x", eeg(2, true))?;

  assert!(
    writer
      .add_stream("eeg", StreamKind::Neural, 500.0, "x", eeg(2, true))
      .is_err(),
    "a repeated name"
  );

  assert!(writer.append_span(stream, &[0.0; 3], None).is_err(), "not whole rows");
  assert!(writer.append_span(stream, &[], None).is_err(), "an empty span");

  let span = writer.append_span(stream, &[0.0; 8], None)?;

  let unregistered = the_ir::ContentId::of(Level::Sentence, "never registered");

  assert!(
    writer
      .add_event(Event {
        text: Some(unregistered),
        ..Event::new(EventKind::Sentence)
      })
      .is_err()
  );

  assert!(
    writer
      .add_event(Event {
        parent: Some(the_ir::EventId(0)),
        ..Event::new(EventKind::Word)
      })
      .is_err(),
    "a parent must be written first"
  );

  let sentence = writer.add_event(Event::new(EventKind::Sentence))?;

  assert!(
    writer.add_extent(sentence, stream, span, 2, 3).is_err(),
    "rows 2..5 leave a 4-row span"
  );

  assert!(
    writer.add_extent(sentence, stream, span, 0, 0).is_err(),
    "an empty extent"
  );

  assert!(writer.add_extent(sentence, stream, the_ir::SpanId(1), 0, 1).is_err());

  assert!(
    writer.set_feature(sentence, 0, 1.0).is_err(),
    "TRT belongs to word events"
  );

  assert!(writer.set_feature(sentence, 1, 1.0).is_err(), "no such feature");

  let repeated = vec![common::trt(), common::trt()];

  assert!(
    RecordingWriter::create(
      dir.path(),
      id("S1", "NR"),
      SignalForm::Continuous,
      provenance(),
      repeated
    )
    .is_err()
  );

  Ok(())
}

#[test]
fn a_tampered_artifact_is_refused_on_open() -> TestResult {
  // A parent pointing forward.
  let dir = tempfile::tempdir()?;
  reading(dir.path(), "S1", "Hello world", true)?;

  let mut events: Vec<[i64; layout::event::WIDTH]> = Recording::open(dir.path())?.events()?.to_vec();
  events[0][layout::event::PARENT] = 3;
  std::fs::remove_file(dir.path().join(EVENTS))?;

  NpyWriter::write_array(
    dir.path(),
    EVENTS,
    &[events.len() as u64, layout::event::WIDTH as u64],
    events.as_flattened(),
  )?;

  let error = Recording::open(dir.path())
    .err()
    .ok_or("a forward parent was accepted")?;

  assert!(error.to_string().contains("not an earlier row"), "{error}");

  // An extent past its span's end.
  let dir = tempfile::tempdir()?;
  reading(dir.path(), "S1", "Hello world", true)?;

  let mut extents: Vec<[i64; 5]> = Recording::open(dir.path())?.extents()?.to_vec();
  extents[0][extent::DURATION] = 11;
  std::fs::remove_file(dir.path().join(layout::EXTENTS))?;

  NpyWriter::write_array(
    dir.path(),
    layout::EXTENTS,
    &[extents.len() as u64, 5],
    extents.as_flattened(),
  )?;

  assert!(Recording::open(dir.path()).is_err());

  // Another IR version.
  let dir = tempfile::tempdir()?;
  reading(dir.path(), "S1", "Hello world", true)?;

  let path = dir.path().join(layout::RECORDING_JSON);

  let text =
    std::fs::read_to_string(&path)?.replace(&format!("\"ir_version\": {}", the_ir::IR_VERSION), "\"ir_version\": 99");

  std::fs::write(&path, text)?;

  assert!(matches!(
    Recording::open(dir.path()),
    Err(IrError::Version { found: 99, .. })
  ));

  Ok(())
}

#[test]
fn capabilities_follow_from_the_contents() -> TestResult {
  let root = tempfile::tempdir()?;
  let mut builder = DatasetBuilder::new(card());

  for (n, subject) in ["S1", "S2"].into_iter().enumerate() {
    let dir = root.path().join(subject);
    std::fs::create_dir_all(&dir)?;
    reading(&dir, subject, "Hello world", true)?;
    builder.add(Key::from_bytes([u8::try_from(n)?; 32]), &Recording::open(&dir)?)?;
  }

  let out = root.path().join("dataset");
  std::fs::create_dir_all(&out)?;

  let (index, _) = builder.finish(&out, false, "not checked")?;

  for capability in [
    Capability::TextSentence,
    Capability::TextWord,
    Capability::NeuralSentence,
    Capability::NeuralFixation,
    Capability::EventsWord,
    Capability::GazeStream,
    Capability::GazeFeatures,
    Capability::MontagePositions,
    Capability::SubjectsMulti,
    Capability::StimuliShared,
  ] {
    assert!(index.has(capability), "{capability:?}");
  }

  assert_eq!(
    index.missing(&[Capability::TasksMulti, Capability::NeuralTrial]),
    [Capability::TasksMulti, Capability::NeuralTrial]
  );

  assert_eq!(index.shared_texts, 1);
  assert_eq!(index.subjects, ["S1", "S2"]);

  let dataset = the_ir::Dataset::open(&out)?;
  assert_eq!(dataset.index(), &index);
  assert_eq!(dataset.texts().count(Level::Word), 2);

  Ok(())
}

#[test]
fn different_sentences_are_not_shared_and_a_missing_position_withholds_the_capability() -> TestResult {
  let root = tempfile::tempdir()?;
  let mut builder = DatasetBuilder::new(card());

  for (n, (subject, sentence, positions)) in [("S1", "One two", true), ("S2", "Three four", false)]
    .into_iter()
    .enumerate()
  {
    let dir = root.path().join(subject);
    std::fs::create_dir_all(&dir)?;
    reading(&dir, subject, sentence, positions)?;
    builder.add(Key::from_bytes([u8::try_from(n)?; 32]), &Recording::open(&dir)?)?;
  }

  let (index, _) = builder.finish(root.path(), true, "test")?;
  assert!(!index.has(Capability::StimuliShared));
  assert!(!index.has(Capability::MontagePositions));
  assert!(index.has(Capability::SubjectsMulti));

  Ok(())
}

#[test]
fn shared_texts_and_subjects_match_counting_every_readers_name() -> TestResult {
  // Subjects reading overlapping sentences, one of them twice (two tasks), and an aggregate that reads them all.
  let plan = [
    ("S1", "NR", "Alpha beta", false),
    ("S1", "TSR", "Alpha beta", false),
    ("S2", "NR", "Gamma delta", false),
    ("S3", "NR", "Gamma delta", false),
    ("S3", "TSR", "Epsilon zeta", false),
    ("S4", "NR", "Alpha beta", false),
    ("grand", "NR", "Epsilon zeta", true),
    ("S5", "NR", "Eta theta", false),
  ];

  let root = tempfile::tempdir()?;
  let mut builder = DatasetBuilder::new(card());
  // The definition the interned readers replace: every reader's name, per text, in a set.
  let mut readers: BTreeMap<u64, BTreeSet<String>> = BTreeMap::new();
  let mut subjects = BTreeSet::new();

  for (n, (subject, task, sentence, aggregate)) in plan.into_iter().enumerate() {
    let dir = root.path().join(format!("{n}"));
    std::fs::create_dir_all(&dir)?;
    reading(&dir, subject, sentence, true)?;

    if aggregate || task != "NR" {
      for (from, to) in [
        (r#""aggregate": false"#, &*format!(r#""aggregate": {aggregate}"#)),
        (r#""task": "NR""#, &*format!(r#""task": "{task}""#)),
      ] {
        common::edit_json(&dir, layout::RECORDING_JSON, from, to)?;
      }
    }

    let recording = Recording::open(&dir)?;

    if !aggregate {
      subjects.insert(subject.to_owned());

      for ids in recording.event_texts()? {
        readers
          .entry(ids[layout::event_text::TEXT])
          .or_default()
          .insert(subject.to_owned());
      }
    }

    builder.add(Key::from_bytes([u8::try_from(n)?; 32]), &recording)?;
  }

  let out = root.path().join("dataset");
  std::fs::create_dir_all(&out)?;

  let (index, _) = builder.finish(&out, false, "test")?;

  let shared = readers.values().filter(|names| names.len() >= 2).count() as u64;

  assert_eq!(
    (index.shared_texts, shared),
    (2, 2),
    "alpha beta and gamma delta; epsilon zeta only by S3 and grand"
  );

  assert_eq!(index.subjects, subjects.into_iter().collect::<Vec<_>>());
  assert_eq!(index.subjects, ["S1", "S2", "S3", "S4", "S5"]);
  assert_eq!(index.recordings.len(), plan.len());

  Ok(())
}

#[test]
fn a_dataset_refuses_foreign_or_repeated_recordings_and_emptiness() -> TestResult {
  let root = tempfile::tempdir()?;
  reading(root.path(), "S1", "Hello world", true)?;

  let recording = Recording::open(root.path())?;
  let mut builder = DatasetBuilder::new(card());
  builder.add(Key::from_bytes([1; 32]), &recording)?;

  assert!(
    builder.add(Key::from_bytes([2; 32]), &recording).is_err(),
    "the same identity twice"
  );

  let mut other = card();
  other.id = "other".to_owned();

  assert!(
    DatasetBuilder::new(other.clone())
      .add(Key::from_bytes([1; 32]), &recording)
      .is_err()
  );

  assert!(DatasetBuilder::new(other).finish(root.path(), true, "x").is_err());

  Ok(())
}

proptest! {
  #![proptest_config(ProptestConfig::with_cases(64))]

  /// Any spans and any in-bounds extents read back as the exact samples that were written.
  #[test]
  fn extents_read_back_the_samples_they_cover(
    channels in 1_usize..5,
    spans in prop::collection::vec(1_u64..40, 1..6),
    picks in prop::collection::vec((any::<prop::sample::Index>(), any::<prop::sample::Index>(), 1_u64..10), 1..12),
  ) {
    let dir = tempfile::tempdir().map_err(|e| TestCaseError::fail(e.to_string()))?;
    let run = || -> Result<(), Box<dyn std::error::Error>> {
      let mut writer = RecordingWriter::create(dir.path(), id("S1", "T"), SignalForm::Continuous, provenance(), vec![])?;
      let stream = writer.add_stream("eeg", StreamKind::Neural, 250.0, "test", eeg(channels, false))?;
      let mut all = Vec::new();
      let mut ids = Vec::new();
      for &rows in &spans {
        let base = all.len() as f32;
        let samples: Vec<f32> = (0..rows as usize * channels).map(|v| base + v as f32).collect();
        ids.push(writer.append_span(stream, &samples, None)?);
        all.push(samples);
      }
      let mut expected = Vec::new();
      for (span_pick, onset_pick, len) in &picks {
        let span = span_pick.index(spans.len());
        let rows = spans[span];
        let duration = (*len).min(rows);
        let onset = onset_pick.index(usize::try_from(rows - duration + 1)?) as u64;
        let event = writer.add_event(Event::new(EventKind::Trial))?;
        writer.add_extent(event, stream, ids[span], onset, duration)?;
        let first = usize::try_from(onset)? * channels;
        let last = usize::try_from(onset + duration)? * channels;
        expected.push(all[span][first..last].to_vec());
      }
      writer.finish()?;

      let recording = Recording::open(dir.path())?;
      for (row, want) in recording.extents()?.iter().zip(&expected) {
        assert_eq!(recording.extent_samples(row)?, want.as_slice());
      }
      Ok(())
    };
    run().map_err(|e| TestCaseError::fail(e.to_string()))?;
  }
}

#[test]
fn an_adopted_part_is_read_through_its_spans_and_its_entry_is_reused() -> TestResult {
  let source_dir = tempfile::tempdir()?;
  let values: Vec<f32> = (0..2 * 12).map(|v| v as f32).collect();
  let entry = NpyWriter::write_array(source_dir.path(), "eeg.npy", &[12, 2], &values)?;
  let source = source_dir.path().join("eeg.npy");

  let dir = tempfile::tempdir()?;
  let mut writer = RecordingWriter::create(dir.path(), id("S1", "T"), SignalForm::Continuous, provenance(), vec![])?;
  let stream = writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", eeg(2, true))?;
  let narrow = writer.add_stream("narrow", StreamKind::Neural, 500.0, "test", eeg(3, true))?;

  assert!(
    writer.adopt_part(narrow, &source, Some(&entry)).is_err(),
    "two columns are not three"
  );

  let part = writer.adopt_part(stream, &source, Some(&entry))?;
  let first = writer.add_span(stream, part, 0, 4, None)?;

  assert!(
    writer.add_span(stream, part, 3, 2, None).is_err(),
    "overlaps the first span"
  );

  assert!(writer.add_span(stream, part, 10, 3, None).is_err(), "leaves the part");

  // Rows 4..6 stay uncovered: an adopted file may hold rows the adapter reassembled elsewhere.
  let second = writer.add_span(stream, part, 6, 6, Some(0))?;
  let written = writer.append_span(stream, &[-1.0; 2 * 3], None)?;

  assert!(
    writer.add_span(stream, the_ir::PartId(1), 0, 1, None).is_err(),
    "the written part's spans are appended"
  );

  for (n, span) in [first, second, written].into_iter().enumerate() {
    let event = writer.add_event(Event {
      ordinal: u32::try_from(n)?,
      ..Event::new(EventKind::Trial)
    })?;

    writer.add_extent(event, stream, span, 1, 2)?;
  }

  writer.append_span(narrow, &[0.0; 3], None)?;

  let (meta, entries) = writer.finish()?;

  assert_eq!(meta.streams[0].parts, [12, 3]);
  assert_eq!(meta.streams[0].rows, 4 + 6 + 3, "rows count what spans cover");

  let adopted = entries
    .iter()
    .find(|e| e.path == layout::part_path("eeg", 0))
    .ok_or("the adopted part's entry")?;

  assert_eq!(adopted.blake3, entry.blake3);

  let recording = Recording::open(dir.path())?;
  let extents = recording.extents()?;

  assert_eq!(recording.extent_samples(&extents[0])?, &values[2..6]);
  assert_eq!(recording.extent_samples(&extents[1])?, &values[14..18]);
  assert_eq!(recording.extent_samples(&extents[2])?, &[-1.0; 4]);
  assert_eq!(recording.span_samples(0, 1)?, &values[12..24]);

  Ok(())
}

#[test]
fn a_stream_without_spans_is_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut writer = RecordingWriter::create(dir.path(), id("S1", "T"), SignalForm::Continuous, provenance(), vec![])?;
  writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", eeg(2, true))?;

  assert!(writer.finish().is_err());

  Ok(())
}

#[test]
fn timing_and_role_round_trip_and_unknown_codes_are_refused() -> TestResult {
  let dir = tempfile::tempdir()?;

  let mut writer = RecordingWriter::create(
    dir.path(),
    id("S1", "T"),
    SignalForm::Epoched {
      window_ns: [-50_000_000, 550_000_000],
    },
    provenance(),
    vec![],
  )?;

  let stream = writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", eeg(2, true))?;
  let span = writer.append_span(stream, &[0.0; 2 * 300], None)?;

  let event = writer.add_event(Event {
    timing: the_ir::Timing::ForcedAlignment,
    role: the_ir::Role::Attended,
    ..Event::new(EventKind::WordOnset)
  })?;

  writer.add_extent(event, stream, span, 0, 300)?;
  writer.finish()?;

  let recording = Recording::open(dir.path())?;
  let row = recording.events()?[0];

  assert_eq!(row[layout::event::TIMING], the_ir::Timing::ForcedAlignment.code());
  assert_eq!(row[layout::event::ROLE], the_ir::Role::Attended.code());

  assert_eq!(
    recording.meta().form,
    SignalForm::Epoched {
      window_ns: [-50_000_000, 550_000_000]
    }
  );

  let mut events: Vec<[i64; layout::event::WIDTH]> = recording.events()?.to_vec();
  drop(recording);
  events[0][layout::event::TIMING] = 99;
  std::fs::remove_file(dir.path().join(EVENTS))?;

  NpyWriter::write_array(
    dir.path(),
    EVENTS,
    &[1, layout::event::WIDTH as u64],
    events.as_flattened(),
  )?;

  let error = Recording::open(dir.path())
    .err()
    .ok_or("an unknown timing code was accepted")?;

  assert!(error.to_string().contains("timing 99"), "{error}");

  Ok(())
}

#[test]
fn an_aggregate_recording_counts_as_no_subject() -> TestResult {
  let root = tempfile::tempdir()?;
  let mut builder = DatasetBuilder::new(card());

  for (n, subject) in ["S1", "grand-average"].into_iter().enumerate() {
    let dir = root.path().join(subject);
    std::fs::create_dir_all(&dir)?;
    reading(&dir, subject, "Hello world", true)?;

    if n == 1 {
      let path = dir.join(layout::RECORDING_JSON);
      let text = std::fs::read_to_string(&path)?.replace("\"aggregate\": false", "\"aggregate\": true");
      std::fs::write(&path, text)?;
    }

    builder.add(Key::from_bytes([u8::try_from(n)?; 32]), &Recording::open(&dir)?)?;
  }

  let (index, _) = builder.finish(root.path(), false, "test")?;
  assert_eq!(index.subjects, ["S1"]);
  assert!(!index.has(Capability::SubjectsMulti));

  assert!(
    !index.has(Capability::StimuliShared),
    "an average shares no reading with anyone"
  );

  Ok(())
}

#[test]
fn the_writer_keeps_the_span_order_readers_require() -> TestResult {
  let source_dir = tempfile::tempdir()?;
  let entry = NpyWriter::write_array(source_dir.path(), "eeg.npy", &[4, 2], &[0.0_f32; 8])?;
  let source = source_dir.path().join("eeg.npy");

  // Appending opens part 0; adopting makes part 1; appending to part 0 after a part-1 span would break the order.
  let dir = tempfile::tempdir()?;
  let mut writer = RecordingWriter::create(dir.path(), id("S1", "T"), SignalForm::Continuous, provenance(), vec![])?;
  let stream = writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", eeg(2, true))?;
  writer.append_span(stream, &[0.0; 4], None)?;

  let adopted = writer.adopt_part(stream, &source, Some(&entry))?;
  writer.add_span(stream, adopted, 0, 2, None)?;

  assert!(
    writer.append_span(stream, &[0.0; 4], None).is_err(),
    "part 0 after part 1"
  );

  // Two adopted parts: spans of the earlier part cannot follow the later one's.
  let dir = tempfile::tempdir()?;
  let mut writer = RecordingWriter::create(dir.path(), id("S1", "T"), SignalForm::Continuous, provenance(), vec![])?;
  let stream = writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", eeg(2, true))?;
  let first = writer.adopt_part(stream, &source, Some(&entry))?;
  let second = writer.adopt_part(stream, &source, Some(&entry))?;
  writer.add_span(stream, second, 0, 2, None)?;

  assert!(writer.add_span(stream, first, 0, 2, None).is_err());

  writer.finish()?;
  Recording::open(dir.path())?;

  Ok(())
}

#[test]
fn the_event_tree_and_word_levels_are_enforced() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut writer = RecordingWriter::create(dir.path(), id("S1", "T"), SignalForm::Continuous, provenance(), vec![])?;
  let sentence_text = writer.text(Level::Sentence, "A b.")?;

  let sentence = writer.add_event(Event {
    text: Some(sentence_text),
    ..Event::new(EventKind::Sentence)
  })?;

  assert!(
    writer
      .add_event(Event {
        parent: Some(sentence),
        ..Event::new(EventKind::Fixation)
      })
      .is_err(),
    "a fixation sits on a word, not a sentence"
  );

  assert!(
    writer
      .add_event(Event {
        parent: Some(sentence),
        ..Event::new(EventKind::Sentence)
      })
      .is_err()
  );

  assert!(
    writer
      .add_event(Event {
        parent: Some(sentence),
        word: Some(sentence_text),
        ..Event::new(EventKind::Word)
      })
      .is_err(),
    "a word id must be a word-level text"
  );

  let word = writer.text(Level::Word, "A")?;

  let word_event = writer.add_event(Event {
    parent: Some(sentence),
    word: Some(word),
    ..Event::new(EventKind::Word)
  })?;

  writer.add_event(Event {
    parent: Some(word_event),
    ..Event::new(EventKind::Fixation)
  })?;

  Ok(())
}

#[test]
fn counts_that_disagree_with_the_tables_are_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  reading(dir.path(), "S1", "Hello world", true)?;

  let path = dir.path().join(layout::RECORDING_JSON);
  let text = std::fs::read_to_string(&path)?.replace("\"fixation\": 2", "\"fixation\": 3");
  std::fs::write(&path, text)?;

  let error = Recording::open(dir.path())
    .err()
    .ok_or("inflated counts were accepted")?;

  assert!(error.to_string().contains("counts"), "{error}");

  Ok(())
}

#[test]
fn requirements_parse_and_any_option_meets_them() -> TestResult {
  let either = the_ir::Requirement::parse("neural.fixation|neural.word_onset")?;
  assert_eq!(either.to_string(), "neural.fixation|neural.word_onset");
  assert!(either.met_by(&[Capability::NeuralWordOnset]));
  assert!(!either.met_by(&[Capability::NeuralSentence]));
  assert!(the_ir::Requirement::parse("neural.fixation|psychic").is_err());

  Ok(())
}

#[test]
fn precomposed_and_decomposed_text_are_one_stimulus() {
  assert_eq!(
    the_ir::ContentId::of(Level::Word, "caf\u{e9}"),
    the_ir::ContentId::of(Level::Word, "cafe\u{301}")
  );
}
