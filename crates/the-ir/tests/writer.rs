//! What the writer refuses: every misuse is named in an error, and a refused call leaves the writer as it was.

mod common;

use common::{TestResult, assert_entries_are_the_files, invalid_reason, plain_writer, source_part};
use the_ir::layout::{self, EVENT_TEXTS, EVENTS, EXTENTS, FEATURES, RECORDING_JSON, span};
use the_ir::testing::{eeg, id, provenance, trt, writer_with_eeg};
use the_ir::{
  ContentId, Event, EventId, EventKind, IrError, Level, PartId, Recording, RecordingWriter, SignalForm, SpanId,
  StreamId, StreamKind,
};
use the_store::NpyWriter;

#[test]
fn the_writer_refuses_what_the_ir_cannot_hold() -> TestResult {
  let dir = tempfile::tempdir()?;

  let mut writer = RecordingWriter::create(
    dir.path(),
    id("S1", "NR"),
    SignalForm::Continuous,
    provenance(),
    vec![trt()],
  )?;

  // A stream needs a safe name, a positive finite rate and at least one channel.
  for (name, rate, channels, what) in [
    ("EEG!", 500.0, 2, "an unsafe name"),
    ("eeg", 0.0, 2, "a rate of zero"),
    ("eeg", f64::NAN, 2, "no rate"),
    ("eeg", 500.0, 0, "no channels"),
  ] {
    assert!(
      writer
        .add_stream(name, StreamKind::Neural, rate, "x", eeg(channels, true))
        .is_err(),
      "{what}"
    );
  }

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
  let unregistered = ContentId::of(Level::Sentence, "never registered");

  assert!(
    writer
      .add_event(Event {
        text: Some(unregistered),
        ..Event::new(EventKind::Sentence)
      })
      .is_err(),
    "a text must be registered first"
  );

  assert!(
    writer
      .add_event(Event {
        parent: Some(EventId(0)),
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

  assert!(
    writer.add_extent(sentence, stream, SpanId(1), 0, 1).is_err(),
    "no such span"
  );

  assert!(
    writer.set_feature(sentence, 0, 1.0).is_err(),
    "TRT belongs to word events"
  );

  assert!(writer.set_feature(sentence, 1, 1.0).is_err(), "no such feature");

  let repeated = vec![trt(), trt()];

  assert!(
    RecordingWriter::create(
      dir.path(),
      id("S1", "NR"),
      SignalForm::Continuous,
      provenance(),
      repeated
    )
    .is_err(),
    "two features of one name"
  );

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
fn a_stream_without_spans_is_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  let (writer, _) = writer_with_eeg(dir.path())?;

  assert!(invalid_reason(writer.finish()).contains("stream eeg has no spans"));

  Ok(())
}

#[test]
fn the_writer_keeps_the_span_order_readers_require() -> TestResult {
  let source_dir = tempfile::tempdir()?;
  let (source, entry) = source_part(source_dir.path(), 4, 0.0)?;

  // Appending opens part 0; adopting makes part 1; appending to part 0 after a part-1 span would break the order.
  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  writer.append_span(stream, &[0.0; 4], None)?;

  let adopted = writer.adopt_part(stream, &source, Some(&entry))?;
  writer.add_span(stream, adopted, 0, 2, None)?;

  assert!(
    writer.append_span(stream, &[0.0; 4], None).is_err(),
    "part 0 after part 1"
  );

  // Two adopted parts: spans of the earlier part cannot follow the later one's.
  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  let first = writer.adopt_part(stream, &source, Some(&entry))?;
  let second = writer.adopt_part(stream, &source, Some(&entry))?;
  writer.add_span(stream, second, 0, 2, None)?;

  assert!(
    writer.add_span(stream, first, 0, 2, None).is_err(),
    "part 0 after part 1"
  );

  writer.finish()?;
  Recording::open(dir.path())?;

  Ok(())
}

#[test]
fn an_adopted_part_takes_no_empty_overlapping_or_overlong_span() -> TestResult {
  let (dir, source_dir) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (source, _) = source_part(source_dir.path(), 4, 0.0)?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  let part = writer.adopt_part(stream, &source, None)?;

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
fn a_mismatched_entry_is_refused_before_the_part_is_copied() -> TestResult {
  let (dir, source_dir) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (source, mut entry) = source_part(source_dir.path(), 3, 1.0)?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;

  // A folder where the part file goes: any copy into it fails with an I/O error.
  std::fs::create_dir_all(dir.path().join(layout::part_path("eeg", 0)))?;

  assert!(
    matches!(
      writer.adopt_part(stream, &source, Some(&entry)),
      Err(IrError::Io { .. })
    ),
    "a right entry reaches the copy"
  );

  entry.bytes += 1;

  let reason = invalid_reason(writer.adopt_part(stream, &source, Some(&entry)));
  assert!(
    reason.contains("its entry says"),
    "a wrong entry stops before the copy: {reason}"
  );

  Ok(())
}

#[test]
fn a_mismatched_entry_leaves_the_writer_as_it_was() -> TestResult {
  let (dir, source_dir) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (source, mut entry) = source_part(source_dir.path(), 3, 1.0)?;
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

  // A source that does not exist is a store error, not a part.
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
fn the_event_tree_and_word_levels_are_enforced() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut writer = plain_writer(dir.path())?;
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
      .is_err(),
    "a sentence sits at the top"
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
fn every_file_the_writer_writes_has_an_entry_with_its_size_and_hash() -> TestResult {
  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  writer.append_span(stream, &[0.0; 4], Some(7))?;

  let (_, entries) = writer.finish()?;

  let mut paths: Vec<_> = entries.iter().map(|entry| entry.path.as_str()).collect();
  paths.sort_unstable();

  // The description is among them: it is hashed from memory as it is written, so the store never reads it back.
  let mut expected = vec![
    EVENTS.to_owned(),
    EVENT_TEXTS.to_owned(),
    EXTENTS.to_owned(),
    FEATURES.to_owned(),
    RECORDING_JSON.to_owned(),
    layout::TEXT_UNITS.to_owned(),
    layout::TEXT_BYTES.to_owned(),
    layout::part_path("eeg", 0),
    layout::spans_path("eeg"),
  ];

  expected.sort_unstable();

  assert_eq!(paths, expected);

  // Nothing is left for the store to hash: every file in the directory has an entry, with its size and its hash.
  assert_entries_are_the_files(dir.path(), &entries)
}

#[test]
fn a_span_written_in_pieces_is_the_span_appended_whole() -> TestResult {
  // The same samples as one slice and as blocks that end in the middle of a row: the same files, byte for byte.
  let samples: Vec<f32> = (0..2 * 9_u8).map(f32::from).collect();
  let (whole, pieces) = (tempfile::tempdir()?, tempfile::tempdir()?);

  let (mut writer, stream) = writer_with_eeg(whole.path())?;
  writer.append_span(stream, &samples, Some(40))?;
  writer.append_span(stream, &samples[..4], None)?;

  let (whole_meta, whole_entries) = writer.finish()?;

  let (mut writer, stream) = writer_with_eeg(pieces.path())?;
  let mut open = writer.begin_span(stream, Some(40))?;

  for block in [&samples[..5], &samples[5..6], &[][..], &samples[6..]] {
    open.write(block)?;
  }

  let first = open.finish()?;

  let mut open = writer.begin_span(stream, None)?;
  open.write(&samples[..3])?;
  open.write(&samples[3..4])?;

  let second = open.finish()?;

  assert_eq!((first, second), (SpanId(0), SpanId(1)));

  assert_eq!(
    (writer.span_rows(stream, first), writer.span_rows(stream, second)),
    (Some(9), Some(2))
  );

  // The writer is free again once a span is finished: events and extents go on as usual.
  let trial = writer.add_event(Event::new(EventKind::Trial))?;
  writer.add_extent(trial, stream, second, 0, 2)?;

  let (pieces_meta, pieces_entries) = writer.finish()?;

  assert_eq!(pieces_meta.streams, whole_meta.streams);
  assert_eq!(pieces_meta.streams[0].parts, [11]);

  for name in [layout::part_path("eeg", 0), layout::spans_path("eeg")] {
    assert_eq!(
      std::fs::read(pieces.path().join(&name))?,
      std::fs::read(whole.path().join(&name))?,
      "{name}"
    );

    let entry = |entries: &[the_store::FileEntry]| entries.iter().find(|entry| entry.path == name).cloned();
    assert_eq!(entry(&pieces_entries), entry(&whole_entries), "{name}");
  }

  let recording = Recording::open(pieces.path())?;
  assert_eq!(recording.span_samples(0, 0)?, samples.as_slice());
  assert_eq!(recording.span_samples(0, 1)?, &samples[..4]);
  assert_eq!(recording.spans(0)?, [[0, 0, 9, 40], [0, 9, 2, layout::NONE]]);

  Ok(())
}

#[test]
fn a_span_left_unfinished_stops_the_recording() -> TestResult {
  // Dropped without `finish`: its samples are in the part, and no span covers them.
  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  writer.append_span(stream, &[0.0; 4], None)?;

  // The span goes out of scope at the end of this block, without `finish`.
  {
    let mut open = writer.begin_span(stream, None)?;
    open.write(&[1.0; 4])?;
  }

  for refused in [
    invalid_reason(writer.begin_span(stream, None).map(|_| ())),
    invalid_reason(writer.append_span(stream, &[0.0; 2], None)),
    invalid_reason(writer.finish()),
  ] {
    assert!(
      refused.contains("stream eeg has a span that was begun and never finished"),
      "{refused}"
    );
  }

  // Finished with half a row, or with nothing written: refused, and the stream stays unfinished.
  for values in [&[0.0_f32; 3][..], &[][..]] {
    let dir = tempfile::tempdir()?;
    let (mut writer, stream) = writer_with_eeg(dir.path())?;
    let mut open = writer.begin_span(stream, None)?;
    open.write(values)?;

    let reason = invalid_reason(open.finish());

    assert!(
      reason.contains("not a whole, non-empty number of 2-channel rows"),
      "{reason}"
    );

    assert!(invalid_reason(writer.finish()).contains("begun and never finished"));
  }

  // Another stream of the same writer is not held back by it while the writer lives.
  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  let other = writer.add_stream("meg", StreamKind::Neural, 1000.0, "test", eeg(1, false))?;
  let _ = writer.begin_span(stream, None)?;

  writer.append_span(other, &[0.5; 3], None)?;
  assert!(invalid_reason(writer.finish()).contains("stream eeg has a span that was begun"));

  Ok(())
}

#[test]
fn a_refused_append_leaves_the_stream_as_it_was() -> TestResult {
  // A slice of the wrong length is refused before the span is begun, so the next span starts where the last ended.
  let dir = tempfile::tempdir()?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;

  assert!(writer.append_span(stream, &[], None).is_err());
  assert!(writer.append_span(stream, &[0.0; 3], None).is_err());

  assert!(
    !dir.path().join(layout::part_path("eeg", 0)).exists(),
    "no part was opened"
  );

  writer.append_span(stream, &[1.0, 2.0], None)?;
  assert!(writer.append_span(stream, &[0.0; 5], None).is_err());

  writer.append_span(stream, &[3.0, 4.0], None)?;

  let (meta, _) = writer.finish()?;
  assert_eq!((meta.streams[0].parts.as_slice(), meta.streams[0].spans), (&[2][..], 2));

  let recording = Recording::open(dir.path())?;
  assert_eq!(recording.part(0, 0)?, [1.0, 2.0, 3.0, 4.0]);
  assert_eq!(recording.spans(0)?, [[0, 0, 1, layout::NONE], [0, 1, 1, layout::NONE]]);

  Ok(())
}

#[test]
fn a_span_cannot_start_before_its_recording() -> TestResult {
  // The spans table marks an unknown start with -1, so a known start is never negative; the reader refuses one too.
  let (dir, source_dir) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (source, _) = source_part(source_dir.path(), 4, 0.0)?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
  let part = writer.adopt_part(stream, &source, None)?;

  for start_ns in [-1, -5, i64::MIN] {
    let refused = [
      invalid_reason(writer.add_span(stream, part, 0, 1, Some(start_ns))),
      invalid_reason(writer.append_span(stream, &[0.0; 2], Some(start_ns))),
      invalid_reason(writer.begin_span(stream, Some(start_ns)).map(|_| ())),
    ];

    for reason in refused {
      assert!(reason.contains("before its recording starts"), "{start_ns}: {reason}");
    }
  }

  // Each refusal left the stream as it was: the same spans are accepted with a start at or after the recording's.
  writer.add_span(stream, part, 0, 1, Some(0))?;
  writer.append_span(stream, &[0.0; 2], Some(2_000_000))?;
  writer.finish()?;

  let recording = Recording::open(dir.path())?;
  let starts: Vec<i64> = recording.spans(0)?.iter().map(|row| row[span::START_NS]).collect();

  assert_eq!(starts, [0, 2_000_000]);

  Ok(())
}

#[test]
fn a_part_that_cannot_be_copied_is_not_adopted() -> TestResult {
  let (dir, source_dir) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (source, _) = source_part(source_dir.path(), 3, 1.0)?;
  let (mut writer, stream) = writer_with_eeg(dir.path())?;

  // A folder where the part file would go: the source maps and has the right shape, but the copy cannot be made.
  let target = dir.path().join(layout::part_path("eeg", 0));
  std::fs::create_dir_all(&target)?;

  assert!(matches!(
    writer.adopt_part(stream, &source, None),
    Err(IrError::Io { path, .. }) if path == target
  ));

  assert!(
    writer.add_span(stream, PartId(0), 0, 1, None).is_err(),
    "no part was added"
  );

  // With the obstacle gone the same call adopts the part as the stream's first.
  std::fs::remove_dir(&target)?;
  assert_eq!(writer.adopt_part(stream, &source, None)?, PartId(0));

  Ok(())
}
