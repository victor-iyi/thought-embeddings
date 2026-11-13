//! What is written reads back exactly, and a read never reaches past what a span or an extent covers.

#![expect(
  clippy::cast_precision_loss,
  clippy::cast_possible_truncation,
  reason = "sample values here are small counters (below 2^16), exact in f32, and row counts fit any pointer width"
)]

mod common;

use common::{TestResult, forge, invalid_reason, plain_writer};
use proptest::prelude::*;
use the_ir::layout::{self, EVENTS, FEATURES, extent, span};
use the_ir::testing::{eeg, gaze, id, provenance, reading, writer_with_eeg};
use the_ir::{
  ContentId, Event, EventKind, Level, PartId, Recording, RecordingWriter, Role, SignalForm, StreamKind, Timing,
};
use the_store::NpyWriter;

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
    recording.texts().get(ContentId(sentence)),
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
      let mut writer = plain_writer(dir.path())?;
      let stream = writer.add_stream("eeg", StreamKind::Neural, 250.0, "test", eeg(channels, false))?;
      let mut all = Vec::new();
      let mut ids = Vec::new();

      // Each span's samples start at a value of their own, so a read from the wrong span cannot pass.
      for &rows in &spans {
        let base = all.len() as f32;
        let samples: Vec<f32> = (0..rows as usize * channels).map(|v| base + v as f32).collect();

        ids.push(writer.append_span(stream, &samples, None)?);
        all.push(samples);
      }

      let mut expected = Vec::new();

      // One trial per pick, over an in-bounds range of the picked span.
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

  /// However a span's samples are cut into pieces, the recording reads back exactly the samples that were written.
  #[test]
  fn a_span_cut_anywhere_reads_back_whole(
    channels in 1_usize..4,
    rows in 1_usize..40,
    cuts in prop::collection::vec(any::<prop::sample::Index>(), 0..6),
  ) {
    let dir = tempfile::tempdir().map_err(|e| TestCaseError::fail(e.to_string()))?;

    let run = || -> Result<(), Box<dyn std::error::Error>> {
      let samples: Vec<f32> = (0..rows * channels).map(|v| v as f32).collect();

      // Places to cut the values at, in order, the last one at the end: a piece may be empty or end mid-row.
      let mut cuts: Vec<usize> = cuts.iter().map(|cut| cut.index(samples.len() + 1)).collect();
      cuts.sort_unstable();
      cuts.push(samples.len());

      let mut writer = plain_writer(dir.path())?;
      let stream = writer.add_stream("eeg", StreamKind::Neural, 250.0, "test", eeg(channels, false))?;
      let mut span = writer.begin_span(stream, Some(0))?;
      let mut from = 0;

      for cut in cuts {
        span.write(&samples[from..cut])?;
        from = cut;
      }

      let span = span.finish()?;
      assert_eq!(writer.span_rows(stream, span), Some(rows as u64));

      writer.finish()?;

      let recording = Recording::open(dir.path())?;
      assert_eq!(recording.span_samples(0, 0)?, samples.as_slice());
      assert_eq!(recording.meta().streams[0].parts, [rows as u64]);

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
  let (mut writer, stream) = writer_with_eeg(dir.path())?;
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
    writer.add_span(stream, PartId(1), 0, 1, None).is_err(),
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
    timing: Timing::ForcedAlignment,
    role: Role::Attended,
    ..Event::new(EventKind::WordOnset)
  })?;

  writer.add_extent(event, stream, span, 0, 300)?;
  writer.finish()?;

  let recording = Recording::open(dir.path())?;
  let row = recording.events()?[0];

  assert_eq!(row[layout::event::TIMING], Timing::ForcedAlignment.code());
  assert_eq!(row[layout::event::ROLE], Role::Attended.code());

  assert_eq!(
    recording.meta().form,
    SignalForm::Epoched {
      window_ns: [-50_000_000, 550_000_000]
    }
  );

  // The recording is dropped before its table is rewritten: a mapped file must not change under its map.
  let mut events: Vec<[i64; layout::event::WIDTH]> = recording.events()?.to_vec();
  drop(recording);

  events[0][layout::event::TIMING] = 99;

  forge(
    dir.path(),
    EVENTS,
    &[1, layout::event::WIDTH as u64],
    events.as_flattened(),
  )?;

  assert!(invalid_reason(Recording::open(dir.path())).contains("timing 99"));

  Ok(())
}

#[test]
fn a_recording_without_features_has_no_features_table() -> TestResult {
  let dir = tempfile::tempdir()?;
  let mut writer = plain_writer(dir.path())?;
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
fn an_extent_built_by_hand_cannot_read_past_its_span() -> TestResult {
  // Two 4-row spans back to back in one part: rows 4..8 of the part belong to the second span.
  let dir = tempfile::tempdir()?;
  let first: Vec<f32> = (0..8_u8).map(f32::from).collect();
  let second: Vec<f32> = (8..16_u8).map(f32::from).collect();

  let (mut writer, stream) = writer_with_eeg(dir.path())?;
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
fn the_events_with_neural_samples_are_the_same_on_any_number_of_threads_for_short_and_long_tables() -> TestResult {
  // Fewer extents than a parallel read takes, and many times more.
  for events in [7_usize, 40_000] {
    let dir = tempfile::tempdir()?;
    let mut writer = plain_writer(dir.path())?;
    let neural = writer.add_stream("eeg", StreamKind::Neural, 500.0, "test", eeg(1, false))?;
    let other = writer.add_stream("gaze", StreamKind::Gaze, 60.0, "test", gaze())?;
    let neural_span = writer.append_span(neural, &[0.0; 4], None)?;
    let other_span = writer.append_span(other, &[0.0; 2 * 4], None)?;
    let mut expected = Vec::with_capacity(events);

    // Every third event has no extent, every seventh has one in each stream, and the rest alternate: so a flag is
    // set by no extent, by one, and by one of two.
    for n in 0..events {
      let event = writer.add_event(Event::new(EventKind::Trial))?;
      let (in_neural, in_other) = (
        n % 3 != 0 && (n % 2 == 0 || n % 7 == 0),
        n % 3 != 0 && (n % 2 == 1 || n % 7 == 0),
      );

      if in_other {
        writer.add_extent(event, other, other_span, 0, 4)?;
      }

      if in_neural {
        writer.add_extent(event, neural, neural_span, 0, 4)?;
      }

      expected.push(in_neural);
    }

    writer.finish()?;

    let recording = Recording::open(dir.path())?;

    assert!(expected.iter().any(|&flag| flag) && expected.iter().any(|&flag| !flag));

    for threads in [1, 2, 8] {
      let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

      assert_eq!(
        pool.install(|| recording.neural_events())?,
        expected,
        "{events} events on {threads} threads"
      );
    }
  }

  Ok(())
}
