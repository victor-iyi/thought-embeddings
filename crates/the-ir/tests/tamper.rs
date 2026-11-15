//! What opening refuses: every way an artifact can be tampered with.
//!
//! Each forgery is refused with the right error, and no forged value makes a check overflow.

mod common;

use std::path::Path;

use common::{TestResult, edit_json, forge, invalid_reason, source_part};
use the_ir::layout::{
  self, EVENT_TEXTS, EVENTS, EXTENTS, FEATURES, NONE, RECORDING_JSON, event, event_text, extent, span,
};
use the_ir::testing::{reading, trial, writer_with_eeg};
use the_ir::{ContentId, Event, EventKind, IrError, Level, Recording, RecordingMeta, StreamKind};
use the_store::{Npy, NpyDtype};

/// Opens the artifact `build` writes after `tamper` changed it, and returns the reason it was refused.
///
/// # Panics
///
/// As [`invalid_reason`], when the tampered artifact opens or fails another way.
fn refused<E: Into<Box<dyn std::error::Error>>>(
  build: impl FnOnce(&Path) -> Result<(), E>,
  tamper: impl FnOnce(&Path) -> TestResult,
) -> Result<String, Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  build(dir.path()).map_err(Into::into)?;
  tamper(dir.path())?;

  Ok(invalid_reason(Recording::open(dir.path())))
}

/// Opens the reading fixture after `tamper` changed it, and returns the reason it was refused.
///
/// # Panics
///
/// As [`invalid_reason`], when the tampered fixture opens or fails another way.
fn refused_after(tamper: impl FnOnce(&Path) -> TestResult) -> Result<String, Box<dyn std::error::Error>> {
  refused(|dir| reading(dir, "S1", "Hello world", true), tamper)
}

#[test]
#[should_panic(expected = "expected an invalid-IR error, got Ok(")]
fn the_refusal_helper_fails_when_nothing_is_refused() {
  // The guard on every tampering test below: an untampered fixture opens, so asking for its refusal must fail.
  let _ = refused_after(|_| Ok(()));
}

#[test]
fn opening_names_a_missing_or_malformed_description() -> TestResult {
  let dir = tempfile::tempdir()?;

  assert!(matches!(Recording::open(dir.path()), Err(IrError::Io { .. })));
  assert!(matches!(RecordingMeta::read(dir.path()), Err(IrError::Io { .. })));

  std::fs::write(dir.path().join(RECORDING_JSON), "{ not json")?;

  assert!(matches!(Recording::open(dir.path()), Err(IrError::Json { .. })));
  assert!(matches!(RecordingMeta::read(dir.path()), Err(IrError::Json { .. })));

  Ok(())
}

#[test]
fn a_tampered_artifact_is_refused_on_open() -> TestResult {
  // A parent pointing forward.
  let reason = refused_after(|dir| tamper_events(dir, |events| events[0][event::PARENT] = 3))?;
  assert!(reason.contains("not an earlier row"), "{reason}");

  // An extent past its span's end.
  let reason = refused_after(|dir| tamper_extents(dir, |extents| extents[0][extent::DURATION] = 11))?;
  assert!(reason.contains("leaves its span"), "{reason}");

  // Another IR version.
  let dir = tempfile::tempdir()?;
  reading(dir.path(), "S1", "Hello world", true)?;

  let version = format!("\"ir_version\": {}", the_ir::IR_VERSION);
  edit_json(dir.path(), RECORDING_JSON, &version, "\"ir_version\": 99")?;

  assert!(matches!(
    Recording::open(dir.path()),
    Err(IrError::Version { found: 99, .. })
  ));

  Ok(())
}

#[test]
fn counts_that_disagree_with_the_tables_are_refused() -> TestResult {
  let reason = refused_after(|dir| edit_json(dir, RECORDING_JSON, "\"fixation\": 2", "\"fixation\": 3"))?;
  assert!(reason.contains("recording.json counts"), "{reason}");

  Ok(())
}

#[test]
fn a_description_the_writer_would_refuse_is_refused_on_open() -> TestResult {
  let edit = |change: fn(&mut serde_json::Value)| {
    move |dir: &Path| -> TestResult {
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
fn the_description_alone_is_refused_for_what_makes_its_names_unsafe() -> TestResult {
  // `RecordingMeta::read` maps nothing, yet a name that would leave the directory never comes back from it.
  let dir = tempfile::tempdir()?;
  reading(dir.path(), "S1", "Hello world", true)?;

  assert_eq!(RecordingMeta::read(dir.path())?.streams[1].name, "gaze");

  edit_json(
    dir.path(),
    RECORDING_JSON,
    "\"name\": \"gaze\"",
    "\"name\": \"../gaze\"",
  )?;

  assert!(invalid_reason(RecordingMeta::read(dir.path())).contains("not [a-z0-9_]+"));

  let version = format!("\"ir_version\": {}", the_ir::IR_VERSION);
  edit_json(dir.path(), RECORDING_JSON, &version, "\"ir_version\": 1")?;

  assert!(matches!(
    RecordingMeta::read(dir.path()),
    Err(IrError::Version { found: 1, .. })
  ));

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
fn a_span_that_starts_at_a_negative_time_is_refused() -> TestResult {
  // The fixture's EEG span is the whole 10-row part, with an unknown start time. The only negative time a writer
  // stores is the "unknown" mark, so any other one was never written.
  let spans = layout::spans_path("eeg");

  for start_ns in [-5, NONE - 1, i64::MIN] {
    let reason = refused_after(|dir| forge(dir, &spans, &[1, span::WIDTH as u64], &[0_i64, 0, 10, start_ns]))?;
    assert!(reason.contains("starts at a negative time"), "{start_ns}: {reason}");
  }

  // The same span with the "unknown" mark, or with a start at or after the recording's, opens.
  for start_ns in [NONE, 0, 7_000_000] {
    let dir = tempfile::tempdir()?;
    reading(dir.path(), "S1", "Hello world", true)?;
    forge(dir.path(), &spans, &[1, span::WIDTH as u64], &[0_i64, 0, 10, start_ns])?;

    assert_eq!(Recording::open(dir.path())?.spans(0)?[0][span::START_NS], start_ns);
  }

  Ok(())
}

/// One 2-channel EEG stream of two adopted 4-row parts, each covered by one span: 8 rows in 2 spans.
fn two_parts(dir: &Path) -> TestResult {
  let source_dir = tempfile::tempdir()?;
  let (source, _) = source_part(source_dir.path(), 4, 0.0)?;
  let (mut writer, stream) = writer_with_eeg(dir)?;

  for _ in 0..2 {
    let part = writer.adopt_part(stream, &source, None)?;
    writer.add_span(stream, part, 0, 4, None)?;
  }

  writer.finish()?;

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

/// The rows of table `name` in `dir`, copied out: the map is dropped on return, before anything rewrites the table.
///
/// Read straight from the file, so a recording that an earlier forgery already broke can be tampered with again.
fn rows<T: NpyDtype, const W: usize>(dir: &Path, name: &str) -> Result<Vec<[T; W]>, Box<dyn std::error::Error>> {
  let table = Npy::open(dir.join(name))?;

  Ok(table.as_slice::<T>()?.as_chunks::<W>().0.to_vec())
}

/// Rewrites the events table of the recording in `dir` with `change` applied.
fn tamper_events(dir: &Path, change: impl FnOnce(&mut Vec<[i64; event::WIDTH]>)) -> TestResult {
  let mut events = rows(dir, EVENTS)?;
  change(&mut events);

  forge(
    dir,
    EVENTS,
    &[events.len() as u64, event::WIDTH as u64],
    events.as_flattened(),
  )
}

/// Rewrites the extents table of the recording in `dir` with `change` applied.
fn tamper_extents(dir: &Path, change: impl FnOnce(&mut Vec<[i64; extent::WIDTH]>)) -> TestResult {
  let mut extents = rows(dir, EXTENTS)?;
  change(&mut extents);

  forge(
    dir,
    EXTENTS,
    &[extents.len() as u64, extent::WIDTH as u64],
    extents.as_flattened(),
  )
}

#[test]
fn tampered_events_are_refused_on_open() -> TestResult {
  let reason = refused_after(|dir| tamper_events(dir, |events| events[0][event::KIND] = 9))?;
  assert!(reason.contains("kind 9"), "{reason}");

  let reason = refused_after(|dir| tamper_events(dir, |events| events[0][event::ROLE] = -3))?;
  assert!(reason.contains("role -3"), "{reason}");

  let reason = refused_after(|dir| tamper_events(dir, |events| events[0][event::TIMING] = 99))?;
  assert!(reason.contains("timing 99"), "{reason}");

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

#[test]
fn a_word_index_or_ordinal_no_writer_stores_is_refused() -> TestResult {
  // A writer takes both as `u32`, and stores an absent word index as the "none" mark.
  for (column, value, what) in [
    (event::ORDINAL, -1, "a negative ordinal"),
    (event::ORDINAL, i64::from(u32::MAX) + 1, "an ordinal past u32"),
    (event::WORD_INDEX, -2, "a negative word index that is not the none mark"),
    (event::WORD_INDEX, i64::from(u32::MAX) + 1, "a word index past u32"),
    (event::WORD_INDEX, i64::MIN, "the smallest word index"),
  ] {
    let reason = refused_after(|dir| tamper_events(dir, |events| events[2][column] = value))?;

    assert!(
      reason.contains("event 2 has word index") && reason.contains("outside what a writer stores"),
      "{what}: {reason}"
    );
  }

  // The largest values a writer can store, and the none mark, open.
  let dir = tempfile::tempdir()?;
  reading(dir.path(), "S1", "Hello world", true)?;

  tamper_events(dir.path(), |events| {
    events[1][event::WORD_INDEX] = NONE;
    events[2][event::WORD_INDEX] = i64::from(u32::MAX);
    events[2][event::ORDINAL] = i64::from(u32::MAX);
  })?;

  assert_eq!(
    Recording::open(dir.path())?.events()?[2][event::ORDINAL],
    i64::from(u32::MAX)
  );

  Ok(())
}

/// Rewrites the reading fixture's event texts table with `change` applied.
fn tamper_texts(dir: &Path, change: impl FnOnce(&mut Vec<[u64; event_text::WIDTH]>)) -> TestResult {
  let mut texts = rows(dir, EVENT_TEXTS)?;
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
  assert!(reason.contains("event 0 names text 000000000000002a"), "{reason}");

  // The sentence's own id as event 1's word.
  let reason = refused_after(|dir| tamper_texts(dir, |texts| texts[1][event_text::WORD] = texts[0][event_text::TEXT]))?;

  assert!(
    reason.contains("event 1 names a word that is not a word-level text"),
    "{reason}"
  );

  // A word the recording lacks.
  let reason = refused_after(|dir| tamper_texts(dir, |texts| texts[2][event_text::WORD] = 43))?;
  assert!(reason.contains("event 2 names text 000000000000002b"), "{reason}");

  Ok(())
}

#[test]
fn a_run_of_events_naming_one_unknown_text_is_refused_at_its_first_row() -> TestResult {
  // Rows that repeat the previous row's ids are not looked up again: the first row of a run answers for the rest.
  // Every event of the fixture names the sentence, so replacing it everywhere makes one run of five rows; and the
  // two fixations (rows 3 and 4) follow their word (row 2) with the same word id.
  let reason = refused_after(|dir| {
    tamper_texts(dir, |texts| {
      for row in texts.iter_mut() {
        row[event_text::TEXT] = 42;
      }
    })
  })?;

  assert!(reason.contains("event 0 names text 000000000000002a"), "{reason}");

  let reason = refused_after(|dir| {
    tamper_texts(dir, |texts| {
      for row in &mut texts[2..] {
        row[event_text::WORD] = 43;
      }
    })
  })?;

  assert!(reason.contains("event 2 names text 000000000000002b"), "{reason}");

  // The same run under the sentence's id (a text the recording holds, but not a word): the first row says so.
  let reason = refused_after(|dir| {
    tamper_texts(dir, |texts| {
      let sentence = texts[0][event_text::TEXT];

      for row in &mut texts[2..] {
        row[event_text::WORD] = sentence;
      }
    })
  })?;

  assert!(
    reason.contains("event 2 names a word that is not a word-level text"),
    "{reason}"
  );

  // A run broken by another id is looked up again when it resumes: row 4 alone names the unknown word.
  let reason = refused_after(|dir| tamper_texts(dir, |texts| texts[4][event_text::WORD] = 43))?;
  assert!(reason.contains("event 4 names text 000000000000002b"), "{reason}");

  // The same for the text column: one row in the middle of the sentence's run names an unknown text.
  let reason = refused_after(|dir| tamper_texts(dir, |texts| texts[3][event_text::TEXT] = 42))?;
  assert!(reason.contains("event 3 names text 000000000000002a"), "{reason}");

  // An id that is absent on one row and back on the next is looked up again: the "no text" mark vouches for nothing.
  let reason = refused_after(|dir| {
    tamper_texts(dir, |texts| {
      texts[2][event_text::WORD] = layout::NO_TEXT;
      texts[3][event_text::WORD] = 43;
      texts[4][event_text::WORD] = 43;
    })
  })?;

  assert!(reason.contains("event 3 names text 000000000000002b"), "{reason}");

  Ok(())
}

#[test]
fn tampered_extents_and_features_are_refused_on_open() -> TestResult {
  for change in [
    (|row: &mut [i64; 5]| row[extent::ONSET] = i64::MAX) as fn(&mut [i64; 5]),
    |row| row[extent::EVENT] = 99,
    |row| row[extent::STREAM] = 5,
    |row| row[extent::SPAN] = -1,
    |row| row[extent::DURATION] = 0,
  ] {
    let reason = refused_after(|dir| tamper_extents(dir, |extents| change(&mut extents[0])))?;
    assert!(reason.contains("names no event or leaves its span"), "{reason}");
  }

  let reason = refused_after(|dir| forge(dir, FEATURES, &[4, 1], &[0.0_f32; 4]))?;

  assert!(
    reason.contains("features are F32 of shape [4, 1], expected f32 (5, 1)"),
    "{reason}"
  );

  let reason = refused_after(|dir| edit_json(dir, RECORDING_JSON, "\"extents\": 5", "\"extents\": 4"))?;
  assert!(reason.contains("recording.json counts"), "{reason}");

  Ok(())
}

#[test]
fn features_of_the_right_shape_and_another_dtype_are_refused_on_open() -> TestResult {
  // Five events and one feature: the shape is right, so only the dtype can refuse it. Left unchecked, the recording
  // would open and `features()` would be the first to fail.
  let reason = refused_after(|dir| forge(dir, FEATURES, &[5, 1], &[0.0_f64; 5]))?;

  assert!(
    reason.contains("features are F64 of shape [5, 1], expected f32 (5, 1)"),
    "{reason}"
  );

  let reason = refused_after(|dir| forge(dir, FEATURES, &[5, 1], &[0_i64; 5]))?;
  assert!(reason.contains("features are I64"), "{reason}");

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

/// Writes a recording of `events` trials into `dir`: each has its own label and one row of a two-channel EEG span.
fn many_trials(dir: &Path, events: usize) -> TestResult {
  let (mut writer, stream) = writer_with_eeg(dir)?;
  let span = writer.append_span(stream, &vec![0.0; 2 * events], None)?;

  for row in 0..events {
    let label = writer.text(Level::Label, &format!("label {row}"))?;

    let trial = writer.add_event(Event {
      text: Some(label),
      ..Event::new(EventKind::Trial)
    })?;

    writer.add_extent(trial, stream, span, row as u64, 1)?;
  }

  writer.finish()?;

  Ok(())
}

#[test]
fn a_large_recording_reports_its_lowest_bad_row_on_one_thread_and_on_many() -> TestResult {
  // Enough rows for the checks to run on every core, where rows are checked out of order: the error must still be
  // the lowest failing row's, in the first failing table, for any number of threads.
  let events = 20_000;
  let dir = tempfile::tempdir()?;
  many_trials(dir.path(), events)?;

  // The untampered recording opens the same on one thread and on several.
  for threads in [1, 4] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    assert_eq!(pool.install(|| Recording::open(dir.path()))?.events()?.len(), events);
  }

  // Three bad extents and three bad events; the event table is checked first, and its lowest bad row is 7,001.
  tamper_extents(dir.path(), |extents| {
    for row in [19_000, 5_000, 12_345] {
      extents[row][extent::DURATION] = 0;
    }
  })?;

  let lowest_extent = "extent [5000, 0, 0, 5000, 0] names no event or leaves its span";

  for threads in [1, 2, 8] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let reason = invalid_reason(pool.install(|| Recording::open(dir.path())));

    assert_eq!(reason, lowest_extent, "{threads} threads");
  }

  tamper_events(dir.path(), |events| {
    for row in [18_000, 7_001, 9_999] {
      events[row][event::ROLE] = 77;
    }
  })?;

  for threads in [1, 2, 8] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let reason = invalid_reason(pool.install(|| Recording::open(dir.path())));

    assert_eq!(reason, "event 7001 has timing 0 or role 77", "{threads} threads");
  }

  Ok(())
}
