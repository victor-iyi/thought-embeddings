//! The IR's guards, one by one: every way a writer can be misused and an artifact can be tampered with is refused
//! with the right error, and leaves nothing half-done behind.

mod common;

use common::{TestResult, card, edit_json, eeg, forge, gaze, id, provenance, reading, trt};
use the_ir::layout::{self, EVENT_TEXTS, EVENTS, EXTENTS, FEATURES, RECORDING_JSON, event, event_text, extent, span};
use the_ir::{
  Capability, ContentId, Dataset, DatasetBuilder, Event, EventId, EventKind, IrError, Level, PartId, Recording,
  RecordingWriter, Requirement, SignalForm, SpanId, StreamId, StreamKind,
};
use the_store::{Determinism, Key, NpyWriter, Producer, Recipe, Store};

/// The reason of an [`IrError::Invalid`].
///
/// # Panics
///
/// On success or any other error, so an assertion on the reason can never pass by accident: the `Debug` form of
/// an opened recording contains words such as `span` and `counts`.
fn invalid_reason<T: std::fmt::Debug>(result: Result<T, IrError>) -> String {
  match result {
    Err(IrError::Invalid { reason, .. }) => reason,
    other => panic!("expected an invalid-IR error, got {other:?}"),
  }
}

/// Opens the artifact `build` writes after `tamper` changed it, and returns the reason it was refused.
///
/// # Panics
///
/// As [`invalid_reason`], when the tampered artifact opens or fails another way.
fn refused(
  build: impl FnOnce(&std::path::Path) -> TestResult,
  tamper: impl FnOnce(&std::path::Path) -> TestResult,
) -> Result<String, Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  build(dir.path())?;
  tamper(dir.path())?;

  Ok(invalid_reason(Recording::open(dir.path())))
}

/// Opens the reading fixture after `tamper` changed it, and returns the reason it was refused.
///
/// # Panics
///
/// As [`invalid_reason`], when the tampered fixture opens or fails another way.
fn refused_after(tamper: impl FnOnce(&std::path::Path) -> TestResult) -> Result<String, Box<dyn std::error::Error>> {
  refused(|dir| reading(dir, "S1", "Hello world", true), tamper)
}

/// One 2-channel EEG stream of two adopted 4-row parts, each covered by one span: 8 rows in 2 spans.
fn two_parts(dir: &std::path::Path) -> TestResult {
  let source_dir = tempfile::tempdir()?;
  NpyWriter::write_array(source_dir.path(), "part.npy", &[4, 2], &[0.0_f32; 8])?;

  let source = source_dir.path().join("part.npy");
  let (mut writer, stream) = writer_with_eeg(dir)?;

  for _ in 0..2 {
    let part = writer.adopt_part(stream, &source, None)?;
    writer.add_span(stream, part, 0, 4, None)?;
  }

  writer.finish()?;

  Ok(())
}

#[test]
#[should_panic(expected = "expected an invalid-IR error, got Ok(")]
fn the_refusal_helper_fails_when_nothing_is_refused() {
  // The guard on every tampering test below: an untampered fixture opens, so asking for its refusal must fail.
  let _ = refused_after(|_| Ok(()));
}

/// A writer with one 2-channel EEG stream, in `dir`.
fn writer_with_eeg(dir: &std::path::Path) -> Result<(RecordingWriter, StreamId), IrError> {
  let mut writer = RecordingWriter::create(dir, id("S1", "T"), SignalForm::Continuous, provenance(), vec![trt()])?;
  let stream = writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", eeg(2, true))?;

  Ok((writer, stream))
}

#[test]
fn an_extent_built_by_hand_cannot_read_past_its_span() -> TestResult {
  // Two 4-row spans back to back in one part: rows 4..8 of the part belong to the second span.
  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  let first: Vec<f32> = (0..8_u8).map(f32::from).collect();
  let second: Vec<f32> = (8..16_u8).map(f32::from).collect();
  writer.append_span(stream, &first, None)?;
  writer.append_span(stream, &second, None)?;
  writer.finish()?;

  let recording = Recording::open(dir.path())?;

  assert_eq!(recording.extent_samples(&[0, 0, 0, 1, 3])?, &first[2..8]);
  assert_eq!(recording.extent_samples(&[0, 0, 1, 0, 4])?, second.as_slice());

  for (row, what) in [
    ([0, 0, 0, 2, 3], "past the span's end, into the next span"),
    ([0, 0, 1, -1, 2], "before the span's start, into the previous span"),
    ([0, 0, 0, 0, 0], "empty"),
    ([0, 0, 0, 1, -1], "negative duration"),
    ([0, 0, 0, i64::MAX, 1], "an onset that overflows"),
    ([0, 0, 2, 0, 1], "no such span"),
    ([0, 1, 0, 0, 1], "no such stream"),
    ([0, -1, 0, 0, 1], "a negative stream"),
    ([0, 0, -1, 0, 1], "a negative span"),
  ] {
    assert!(recording.extent_samples(&row).is_err(), "{what}: {row:?}");
  }

  Ok(())
}

#[test]
fn spans_and_parts_are_read_by_index_and_unknown_indices_are_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  reading(dir.path(), "S1", "Hello world", true)?;

  let recording = Recording::open(dir.path())?;

  assert_eq!(recording.stream_index("gaze"), Some(1));
  assert_eq!(recording.stream_index("meg"), None);
  assert_eq!(recording.streams()[1].meta.name, "gaze");
  assert_eq!(recording.part(0, 0)?.len(), 3 * 10);
  assert_eq!(recording.span_samples(1, 0)?, &[1.0; 2 * 10]);
  assert_eq!(recording.dir(), dir.path());
  assert!(recording.part(0, 1).is_err(), "no part 1");
  assert!(recording.part(2, 0).is_err(), "no stream 2");
  assert!(recording.spans(2).is_err());
  assert!(recording.span_samples(0, 1).is_err(), "no span 1");

  Ok(())
}

#[test]
fn a_recording_without_features_has_no_features_table() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut writer = RecordingWriter::create(dir.path(), id("S1", "T"), SignalForm::Continuous, provenance(), vec![])?;
  let stream = writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", eeg(1, false))?;
  writer.append_span(stream, &[0.5], None)?;

  let (meta, entries) = writer.finish()?;

  assert!(!dir.path().join(FEATURES).exists());
  assert!(entries.iter().all(|entry| entry.path != FEATURES));
  assert!(meta.counts.events.is_empty() && meta.counts.texts.is_empty());
  assert_eq!(Recording::open(dir.path())?.features()?, None);

  Ok(())
}

#[test]
fn every_writer_entry_names_a_file_with_its_size() -> TestResult {
  let other = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(other.path())?;
  writer.append_span(stream, &[0.0; 4], Some(7))?;

  let (_, entries) = writer.finish()?;

  let mut paths: Vec<_> = entries.iter().map(|entry| entry.path.as_str()).collect();
  paths.sort_unstable();

  let mut expected = vec![
    EVENTS.to_owned(),
    EVENT_TEXTS.to_owned(),
    EXTENTS.to_owned(),
    FEATURES.to_owned(),
    layout::TEXT_UNITS.to_owned(),
    layout::TEXT_BYTES.to_owned(),
    layout::part_path("eeg", 0),
    layout::spans_path("eeg"),
  ];

  expected.sort_unstable();
  assert_eq!(paths, expected);

  for entry in &entries {
    assert_eq!(
      std::fs::metadata(other.path().join(&entry.path))?.len(),
      entry.bytes,
      "{}",
      entry.path
    );
  }

  Ok(())
}

#[test]
fn the_writer_names_every_misuse() -> TestResult {
  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  let span = writer.append_span(stream, &[0.0; 2 * 5], None)?;
  let missing = StreamId(9);

  for rate in [f64::INFINITY, -500.0, 0.0, -0.0] {
    assert!(
      writer
        .add_stream("x", StreamKind::Neural, rate, "x", eeg(1, true))
        .is_err(),
      "rate {rate}"
    );
  }

  for name in ["", "../eeg", "Eeg", "e eg", "eeg"] {
    assert!(
      writer
        .add_stream(name, StreamKind::Neural, 1.0, "x", eeg(1, true))
        .is_err(),
      "{name:?}"
    );
  }

  assert!(invalid_reason(writer.append_span(missing, &[0.0; 2], None)).contains("no stream 9"));
  assert!(invalid_reason(writer.add_span(missing, PartId(0), 0, 1, None)).contains("no stream 9"));
  assert!(invalid_reason(writer.add_span(stream, PartId(3), 0, 1, None)).contains("no part 3"));
  assert!(invalid_reason(writer.add_span(stream, PartId(0), 0, 1, None)).contains("append_span"));
  assert_eq!(writer.span_rows(stream, span), Some(5));

  assert_eq!(
    (writer.span_rows(stream, SpanId(1)), writer.span_rows(missing, span)),
    (None, None)
  );

  assert!(invalid_reason(writer.add_extent(EventId(0), stream, span, 0, 1)).contains("no event 0"));
  assert!(invalid_reason(writer.set_feature(EventId(0), 0, 1.0)).contains("no event 0"));

  let sentence = writer.add_event(Event::new(EventKind::Sentence))?;
  assert!(invalid_reason(writer.add_extent(sentence, missing, span, 0, 1)).contains("no span"));

  assert!(
    writer.add_extent(sentence, stream, span, u64::MAX, 2).is_err(),
    "an onset that overflows"
  );

  writer.add_extent(sentence, stream, span, 4, 1)?;

  Ok(())
}

#[test]
fn a_feature_needs_a_name_and_the_last_value_set_wins() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut unnamed = trt();
  unnamed.name = String::new();

  assert!(
    RecordingWriter::create(
      dir.path(),
      id("S1", "T"),
      SignalForm::Continuous,
      provenance(),
      vec![unnamed]
    )
    .is_err()
  );

  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  writer.append_span(stream, &[0.0; 2], None)?;

  let sentence = writer.add_event(Event::new(EventKind::Sentence))?;

  let word = writer.add_event(Event {
    parent: Some(sentence),
    ..Event::new(EventKind::Word)
  })?;

  let unset = writer.add_event(Event {
    parent: Some(sentence),
    ..Event::new(EventKind::Word)
  })?;

  writer.set_feature(word, 0, 1.0)?;
  writer.set_feature(word, 0, 2.5)?;
  writer.finish()?;

  let features = Recording::open(dir.path())?.features()?.ok_or("features")?.to_vec();
  assert_eq!(features[word.0], 2.5);
  assert!(features[sentence.0].is_nan() && features[unset.0].is_nan());

  Ok(())
}

#[test]
fn a_mismatched_entry_leaves_the_writer_as_it_was() -> TestResult {
  let source_dir = tempfile::tempdir()?;
  let mut entry = NpyWriter::write_array(source_dir.path(), "eeg.npy", &[3, 2], &[1.0_f32; 6])?;
  let source = source_dir.path().join("eeg.npy");
  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;

  entry.bytes += 1;
  assert!(invalid_reason(writer.adopt_part(stream, &source, Some(&entry))).contains("its entry says"));

  assert!(
    !dir.path().join(layout::part_path("eeg", 0)).exists(),
    "the copy is removed"
  );

  assert!(
    writer.add_span(stream, PartId(0), 0, 1, None).is_err(),
    "no part was added"
  );

  // Without an entry the store hashes the part itself; the part is the first one after the failed attempt.
  assert_eq!(writer.adopt_part(stream, &source, None)?, PartId(0));

  writer.add_span(stream, PartId(0), 1, 2, None)?;

  let (meta, entries) = writer.finish()?;
  assert_eq!(meta.streams[0].parts, [3]);
  assert!(entries.iter().all(|e| e.path != layout::part_path("eeg", 0)));
  assert_eq!(Recording::open(dir.path())?.span_samples(0, 0)?, &[1.0; 4]);

  let missing = source_dir.path().join("missing.npy");
  let (mut writer, stream) = writer_with_eeg(tempfile::tempdir()?.path())?;

  assert!(matches!(
    writer.adopt_part(stream, &missing, None),
    Err(IrError::Store(_))
  ));

  Ok(())
}

#[test]
fn an_adopted_part_must_be_f32() -> TestResult {
  let source_dir = tempfile::tempdir()?;
  NpyWriter::write_array(source_dir.path(), "eeg.npy", &[2, 2], &[1_i64; 4])?;

  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;

  assert!(invalid_reason(writer.adopt_part(stream, &source_dir.path().join("eeg.npy"), None)).contains("not f32"));

  Ok(())
}

#[test]
fn opening_names_a_missing_or_malformed_description() -> TestResult {
  let dir = tempfile::tempdir()?;
  assert!(matches!(Recording::open(dir.path()), Err(IrError::Io { .. })));

  std::fs::write(dir.path().join(RECORDING_JSON), "{ not json")?;
  assert!(matches!(Recording::open(dir.path()), Err(IrError::Json { .. })));

  Ok(())
}

#[test]
fn tampered_spans_are_refused_without_overflowing() -> TestResult {
  let spans = layout::spans_path("eeg");

  for (rows, what) in [
    ([0, i64::MAX, 1, -1], "a start that overflows"),
    ([0, 0, i64::MAX, -1], "rows past the part"),
    ([0, -1, 2, -1], "a negative start"),
    ([0, 0, 0, -1], "an empty span"),
    ([1, 0, 1, -1], "a part that does not exist"),
    ([-1, 0, 1, -1], "a negative part"),
  ] {
    let reason = refused_after(|dir| forge(dir, &spans, &[1, span::WIDTH as u64], &rows))?;
    assert!(reason.contains("out of bounds"), "{what}: {reason}");
  }

  // Two spans out of order, and spans that cover fewer rows than the description counts.
  let reason = refused_after(|dir| forge(dir, &spans, &[2, 4], &[0_i64, 5, 5, -1, 0, 0, 5, -1]))?;
  assert!(reason.contains("out of order"), "{reason}");

  let reason = refused_after(|dir| forge(dir, &spans, &[1, 4], &[0_i64, 0, 9, -1]))?;
  assert!(reason.contains("disagree with its counts"), "{reason}");

  let reason = refused_after(|dir| forge(dir, &spans, &[1, 3], &[0_i64, 0, 10]))?;
  assert!(reason.contains("expected (n, 4)"), "{reason}");

  Ok(())
}

#[test]
fn spans_whose_totals_agree_are_still_checked_one_by_one() -> TestResult {
  // Each forgery keeps 8 rows in the description's span count, so only the per-span check can refuse it.
  let spans = layout::spans_path("eeg");

  let reason = refused(two_parts, |dir| {
    forge(dir, &spans, &[2, 4], &[0_i64, 0, 4, -1, 1, -1, 4, -1])
  })?;

  assert!(
    reason.contains("out of order or out of bounds"),
    "a negative start in a later part: {reason}"
  );

  let reason = refused(two_parts, |dir| {
    forge(dir, &spans, &[3, 4], &[0_i64, 0, 4, -1, 0, 4, 0, -1, 1, 0, 4, -1])?;
    edit_json(dir, RECORDING_JSON, "\"spans\": 2", "\"spans\": 3")
  })?;

  assert!(
    reason.contains("out of order or out of bounds"),
    "an empty span between two: {reason}"
  );

  // The rows still add up, but the description counts one span fewer than the table holds.
  let reason = refused(two_parts, |dir| {
    edit_json(dir, RECORDING_JSON, "\"spans\": 2", "\"spans\": 1")
  })?;

  assert!(reason.contains("disagree with its counts"), "{reason}");

  // The untampered fixture opens, so each refusal above is the forgery's.
  let dir = tempfile::tempdir()?;
  two_parts(dir.path())?;

  assert_eq!(Recording::open(dir.path())?.spans(0)?.len(), 2);

  Ok(())
}

#[test]
fn an_adopted_part_takes_no_empty_overlapping_or_overlong_span() -> TestResult {
  let dir = tempfile::tempdir()?;
  let source_dir = tempfile::tempdir()?;
  NpyWriter::write_array(source_dir.path(), "part.npy", &[4, 2], &[0.0_f32; 8])?;

  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  let part = writer.adopt_part(stream, &source_dir.path().join("part.npy"), None)?;

  for (start, rows, what) in [(0, 0, "empty"), (2, 3, "past the part"), (u64::MAX, 2, "overflowing")] {
    let reason = invalid_reason(writer.add_span(stream, part, start, rows, None));
    assert!(reason.contains("is empty, leaves the part"), "{what}: {reason}");
  }

  writer.add_span(stream, part, 1, 2, None)?;

  let reason = invalid_reason(writer.add_span(stream, part, 2, 1, None));
  assert!(reason.contains("does not follow"), "{reason}");

  writer.add_span(stream, part, 3, 1, None)?;

  Ok(())
}

#[test]
fn a_description_the_writer_would_refuse_is_refused_on_open() -> TestResult {
  let edit = |change: fn(&mut serde_json::Value)| {
    move |dir: &std::path::Path| -> TestResult {
      let path = dir.join(RECORDING_JSON);
      let mut meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
      change(&mut meta);
      std::fs::write(&path, serde_json::to_vec_pretty(&meta)?)?;

      Ok(())
    }
  };

  for rate in [-1.0, 0.0] {
    let reason = refused_after(|dir| {
      edit_json(
        dir,
        RECORDING_JSON,
        "\"rate_hz\": 500.0",
        &format!("\"rate_hz\": {rate}"),
      )
    })?;

    assert!(reason.contains("has rate"), "rate {rate}: {reason}");
  }

  let reason = refused_after(edit(|meta| {
    meta["streams"][1]["montage"]["channels"] = serde_json::json!([]);
  }))?;

  assert!(reason.contains("stream gaze has no channels"), "{reason}");

  let reason = refused_after(edit(|meta| meta["features"][0]["name"] = serde_json::json!("")))?;
  assert!(reason.contains("feature name \"\" is empty or repeated"), "{reason}");

  // A repeated feature with a features table widened to match, so only the name check can refuse it.
  let reason = refused_after(|dir| {
    edit(|meta| {
      let first = meta["features"][0].clone();

      if let Some(features) = meta["features"].as_array_mut() {
        features.push(first);
      }
    })(dir)?;

    forge(dir, FEATURES, &[5, 2], &[0.0_f32; 10])
  })?;

  assert!(reason.contains("feature name \"TRT\" is empty or repeated"), "{reason}");

  Ok(())
}

#[test]
fn a_part_of_the_wrong_shape_or_dtype_is_refused() -> TestResult {
  let part = layout::part_path("eeg", 0);
  let reason = refused_after(|dir| forge(dir, &part, &[10, 2], &[0.0_f32; 20]))?;

  assert!(reason.contains("expected f32 (10, 3)"), "{reason}");

  let reason = refused_after(|dir| forge(dir, &part, &[10, 3], &[0.0_f64; 30]))?;
  assert!(reason.contains("expected f32"), "{reason}");

  Ok(())
}

#[test]
fn an_unsafe_or_repeated_stream_name_is_refused_on_open() -> TestResult {
  let reason = refused_after(|dir| edit_json(dir, RECORDING_JSON, "\"name\": \"gaze\"", "\"name\": \"eeg\""))?;
  assert!(reason.contains("repeated"), "{reason}");

  let reason = refused_after(|dir| edit_json(dir, RECORDING_JSON, "\"name\": \"gaze\"", "\"name\": \"../gaze\""))?;
  assert!(reason.contains("not [a-z0-9_]+"), "{reason}");

  Ok(())
}

/// Rewrites the reading fixture's events table with `change` applied.
fn tamper_events(dir: &std::path::Path, change: impl FnOnce(&mut Vec<[i64; event::WIDTH]>)) -> TestResult {
  let mut events = Recording::open(dir)?.events()?.to_vec();
  change(&mut events);

  forge(
    dir,
    EVENTS,
    &[events.len() as u64, event::WIDTH as u64],
    events.as_flattened(),
  )
}

#[test]
fn tampered_events_are_refused_on_open() -> TestResult {
  let reason = refused_after(|dir| tamper_events(dir, |events| events[0][event::KIND] = 9))?;
  assert!(reason.contains("kind 9"), "{reason}");

  let reason = refused_after(|dir| tamper_events(dir, |events| events[0][event::ROLE] = -3))?;
  assert!(reason.contains("role -3"), "{reason}");

  // Event 3 is a fixation on word 2; hang it on the sentence instead.
  let reason = refused_after(|dir| tamper_events(dir, |events| events[3][event::PARENT] = 0))?;
  assert!(reason.contains("cannot sit under"), "{reason}");

  let reason = refused_after(|dir| tamper_events(dir, |events| events[3][event::PARENT] = -2))?;
  assert!(reason.contains("not an earlier row"), "{reason}");

  // A trial may sit under a trial, so only the row order keeps a trial from being its own (or a later) parent.
  for parent in [0, 1] {
    let reason = refused(
      |dir| trial(dir, "S1", "T", "house", StreamKind::Neural),
      |dir| tamper_events(dir, |events| events[0][event::PARENT] = parent),
    )?;

    assert!(reason.contains("not an earlier row"), "parent {parent}: {reason}");
  }

  // One event fewer than the event texts: the counts check is not reached first.
  let reason = refused_after(|dir| {
    tamper_events(dir, |events| {
      events.pop();
    })
  })?;

  assert!(reason.contains("event text rows"), "{reason}");

  Ok(())
}

/// Rewrites the reading fixture's event texts table with `change` applied.
fn tamper_texts(dir: &std::path::Path, change: impl FnOnce(&mut Vec<[u64; event_text::WIDTH]>)) -> TestResult {
  let mut texts = Recording::open(dir)?.event_texts()?.to_vec();
  change(&mut texts);

  forge(
    dir,
    EVENT_TEXTS,
    &[texts.len() as u64, event_text::WIDTH as u64],
    texts.as_flattened(),
  )
}

#[test]
fn event_texts_must_be_held_and_words_must_be_words() -> TestResult {
  let reason = refused_after(|dir| tamper_texts(dir, |texts| texts[0][event_text::TEXT] = 42))?;
  assert!(reason.contains("which the recording lacks"), "{reason}");

  // The sentence's own id as event 1's word.
  let reason = refused_after(|dir| tamper_texts(dir, |texts| texts[1][event_text::WORD] = texts[0][event_text::TEXT]))?;
  assert!(reason.contains("not a word-level text"), "{reason}");

  Ok(())
}

#[test]
fn tampered_extents_and_features_are_refused_on_open() -> TestResult {
  let tamper = |change: fn(&mut [i64; extent::WIDTH])| {
    move |dir: &std::path::Path| -> TestResult {
      let mut extents = Recording::open(dir)?.extents()?.to_vec();
      change(&mut extents[0]);

      forge(
        dir,
        EXTENTS,
        &[extents.len() as u64, extent::WIDTH as u64],
        extents.as_flattened(),
      )
    }
  };

  for change in [
    (|row: &mut [i64; 5]| row[extent::ONSET] = i64::MAX) as fn(&mut [i64; 5]),
    |row| row[extent::EVENT] = 99,
    |row| row[extent::STREAM] = 5,
    |row| row[extent::SPAN] = -1,
    |row| row[extent::DURATION] = 0,
  ] {
    let reason = refused_after(tamper(change))?;
    assert!(reason.contains("names no event or leaves its span"), "{reason}");
  }

  let reason = refused_after(|dir| forge(dir, FEATURES, &[4, 1], &[0.0_f32; 4]))?;
  assert!(reason.contains("features have shape"), "{reason}");

  let reason = refused_after(|dir| edit_json(dir, RECORDING_JSON, "\"extents\": 5", "\"extents\": 4"))?;
  assert!(reason.contains("recording.json counts"), "{reason}");

  Ok(())
}

#[test]
fn every_capability_has_a_unique_name_that_is_its_serde_form() -> TestResult {
  let mut names = std::collections::BTreeSet::new();

  for capability in Capability::ALL {
    assert_eq!(Capability::from_name(capability.name()), Some(capability));
    assert_eq!(serde_json::to_value(capability)?, capability.name());
    assert!(names.insert(capability.name()), "{capability:?}");
  }

  assert_eq!(Capability::from_name(" text.word"), None, "names match exactly");

  Ok(())
}

#[test]
fn requirements_trim_names_and_refuse_empty_options() -> TestResult {
  let parsed = Requirement::parse(" text.word |text.label")?;
  assert_eq!(parsed.options(), [Capability::TextWord, Capability::TextLabel]);
  assert_eq!(parsed.to_string(), "text.word|text.label");

  for text in ["", "text.word|", "|text.word", "text.word||text.label"] {
    assert!(
      matches!(Requirement::parse(text), Err(IrError::Invalid { .. })),
      "{text:?}"
    );
  }

  Ok(())
}

/// A recording of `subject` doing `task`: one trial labelled `label` whose samples are in `stream_kind`.
fn trial(dir: &std::path::Path, subject: &str, task: &str, label: &str, stream_kind: StreamKind) -> TestResult {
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

/// Builds the `demo` dataset from `(subject, task, label, stream kind)` recordings in `root`.
fn build(
  root: &std::path::Path,
  recordings: &[(&str, &str, &str, StreamKind)],
) -> Result<the_ir::DatasetIndex, Box<dyn std::error::Error>> {
  let mut builder = DatasetBuilder::new(card());

  for (n, &(subject, task, label, kind)) in recordings.iter().enumerate() {
    let dir = root.join(format!("{subject}-{task}"));
    std::fs::create_dir_all(&dir)?;
    trial(&dir, subject, task, label, kind)?;
    builder.add(Key::from_bytes([u8::try_from(n)?; 32]), &Recording::open(&dir)?)?;
  }

  let out = root.join("dataset");
  std::fs::create_dir_all(&out)?;

  Ok(builder.finish(&out, true, "fixture")?.0)
}

#[test]
fn trial_datasets_get_label_and_task_capabilities_and_sorted_recordings() -> TestResult {
  let root = tempfile::tempdir()?;

  let index = build(
    root.path(),
    &[
      ("S2", "imagine", "house", StreamKind::Neural),
      ("S1", "listen", "house", StreamKind::Neural),
      ("S1", "imagine", "face", StreamKind::Neural),
    ],
  )?;

  for capability in [
    Capability::TextLabel,
    Capability::NeuralTrial,
    Capability::NeuralWordOnset,
    Capability::TasksMulti,
    Capability::SubjectsMulti,
    Capability::StimuliShared,
    Capability::MontagePositions,
  ] {
    assert!(index.has(capability), "{capability:?}");
  }

  assert!(!index.has(Capability::GazeStream) && !index.has(Capability::EventsWord));

  assert_eq!(index.capabilities, {
    let mut sorted = index.capabilities.clone();
    sorted.sort_unstable();
    sorted
  });

  let order: Vec<_> = index
    .recordings
    .iter()
    .map(|r| (r.id.subject.as_str(), r.id.task.as_str()))
    .collect();

  assert_eq!(order, [("S1", "imagine"), ("S1", "listen"), ("S2", "imagine")]);
  assert_eq!(index.tasks, ["imagine", "listen"]);
  assert_eq!(index.shared_texts, 1);
  assert_eq!(index.texts["label"], 2);
  assert_eq!(index.recordings[0].streams[0].channels, 2);

  let unmet = [
    Requirement::parse("gaze.stream|events.word")?,
    Requirement::parse("neural.trial")?,
  ];

  assert_eq!(index.unmet(&unmet), [&unmet[0]]);

  Ok(())
}

#[test]
fn samples_in_a_non_neural_stream_give_no_neural_capability() -> TestResult {
  let root = tempfile::tempdir()?;

  let index = build(
    root.path(),
    &[
      ("S1", "T", "house", StreamKind::Gaze),
      ("S2", "T", "house", StreamKind::Gaze),
    ],
  )?;

  assert!(index.has(Capability::GazeStream));
  assert!(!index.has(Capability::NeuralTrial) && !index.has(Capability::StimuliShared));
  assert!(index.subjects.is_empty(), "no subject has neural data");

  assert!(
    !index.has(Capability::MontagePositions),
    "positions need someone with neural data"
  );

  Ok(())
}

#[test]
fn a_neural_stream_after_a_gaze_stream_still_counts_as_neural() -> TestResult {
  // Gaze is stream 0 and EEG stream 1: the sentence has samples only in EEG, the word onset only in gaze.
  let root = tempfile::tempdir()?;
  let dir = root.path().join("rec");
  std::fs::create_dir_all(&dir)?;

  let mut writer = RecordingWriter::create(&dir, id("S1", "T"), SignalForm::Continuous, provenance(), vec![])?;
  let gaze_stream = writer.add_stream("gaze", StreamKind::Gaze, 60.0, "test", gaze())?;
  let eeg_stream = writer.add_stream("eeg", StreamKind::Neural, 250.0, "test", eeg(2, true))?;
  let gaze_span = writer.append_span(gaze_stream, &[0.0; 2 * 4], None)?;
  let eeg_span = writer.append_span(eeg_stream, &[0.0; 2 * 4], None)?;
  let text = writer.text(Level::Sentence, "a cat")?;

  let sentence = writer.add_event(Event {
    text: Some(text),
    ..Event::new(EventKind::Sentence)
  })?;

  writer.add_extent(sentence, eeg_stream, eeg_span, 0, 4)?;

  let onset = writer.add_event(Event::new(EventKind::WordOnset))?;
  writer.add_extent(onset, gaze_stream, gaze_span, 1, 1)?;
  writer.finish()?;

  let mut builder = DatasetBuilder::new(card());
  builder.add(Key::from_bytes([1; 32]), &Recording::open(&dir)?)?;

  let out = root.path().join("dataset");
  std::fs::create_dir_all(&out)?;

  let index = builder.finish(&out, true, "fixture")?.0;

  assert!(index.has(Capability::NeuralSentence), "{:?}", index.capabilities);
  assert!(!index.has(Capability::NeuralWordOnset), "{:?}", index.capabilities);
  assert_eq!(index.subjects, ["S1"]);

  Ok(())
}

#[test]
fn a_text_stored_under_another_texts_id_is_refused_on_open() -> TestResult {
  // Ids are checked against their texts on read, so no recording can smuggle a colliding id into a dataset.
  let dir = tempfile::tempdir()?;
  trial(dir.path(), "S1", "T", "house", StreamKind::Neural)?;

  let id = ContentId::of(Level::Label, "house");

  forge(
    dir.path(),
    layout::TEXT_UNITS,
    &[1, 4],
    &[id.0, u64::from(Level::Label.code()), 0, 5],
  )?;

  forge(dir.path(), layout::TEXT_BYTES, &[5], b"horse")?;
  assert!(invalid_reason(Recording::open(dir.path())).contains("hashes to"));

  Ok(())
}

#[test]
fn a_dataset_refuses_another_version_and_counts_that_disagree_with_its_texts() -> TestResult {
  let root = tempfile::tempdir()?;
  build(root.path(), &[("S1", "T", "house", StreamKind::Neural)])?;

  let dir = root.path().join("dataset");
  let dataset = Dataset::open(&dir)?;

  assert_eq!(dataset.dir(), dir);
  assert_eq!(dataset.texts().len(), 1);

  edit_json(&dir, layout::DATASET_JSON, "\"label\": 1", "\"label\": 2")?;
  assert!(invalid_reason(Dataset::open(&dir)).contains("counts texts"));

  edit_json(&dir, layout::DATASET_JSON, "\"label\": 2", "\"label\": 1")?;

  let version = format!("\"ir_version\": {}", the_ir::IR_VERSION);
  edit_json(&dir, layout::DATASET_JSON, &version, "\"ir_version\": 1")?;

  assert!(matches!(Dataset::open(&dir), Err(IrError::Version { found: 1, .. })));

  std::fs::write(dir.join(layout::DATASET_JSON), "[]")?;
  assert!(matches!(Dataset::open(&dir), Err(IrError::Json { .. })));

  assert!(matches!(
    Dataset::open(root.path().join("absent")),
    Err(IrError::Io { .. })
  ));

  Ok(())
}

#[test]
fn a_dataset_opens_its_recordings_from_the_store() -> TestResult {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  let recipe = Recipe::new("the-ir.test.recording", Producer::built_in("the-ir-tests", "1"));

  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    trial(dir, "S1", "T", "house", StreamKind::Neural).map_err(|e| e.to_string())?;
    Ok(Vec::new())
  })?;

  let mut builder = DatasetBuilder::new(card());
  builder.add(recipe.key(), &Recording::open(&artifact.dir)?)?;

  let out = root.path().join("dataset");
  std::fs::create_dir_all(&out)?;
  builder.finish(&out, false, "test")?;

  let dataset = Dataset::open(&out)?;
  let entry = &dataset.index().recordings[0];
  let recording = dataset.recording(&store, entry)?;

  assert_eq!(recording.meta().id, entry.id);

  let mut gone = entry.clone();
  gone.key = Key::from_bytes([7; 32]);

  assert!(invalid_reason(dataset.recording(&store, &gone)).contains("not in the store"));

  Ok(())
}
