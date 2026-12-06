//! Tests of the recording metadata: per-slot counts, thread-count independence and the constructors.

use super::*;
use crate::ids::{DatasetId, SubjectId, TaskId};
use crate::layout::NONE;

/// The plain way to count, as the oracle: one String per row, counted in a string-keyed map.
fn reference(events: &[[i64; event::WIDTH]], extents: usize, texts: &TextTable) -> RecordingCounts {
  let mut counts = RecordingCounts {
    extents: extents as u64,
    ..RecordingCounts::default()
  };

  for row in events {
    let name = EventKind::from_code(row[event::KIND]).map_or("unknown", EventKind::name);
    *counts.events.entry(name.to_owned()).or_default() += 1;
  }

  for (_, level, _) in texts.iter() {
    *counts.texts.entry(level.name().to_owned()).or_default() += 1;
  }

  counts
}

#[test]
fn counts_by_slot_equal_counting_by_name_row_by_row() -> Result<(), IrError> {
  let mut texts = TextTable::new();

  for (level, text) in [
    (Level::Sentence, "One two."),
    (Level::Sentence, "Three."),
    (Level::Word, "One"),
    (Level::Phoneme, "w"),
    (Level::Passage, "A story."),
  ] {
    texts.insert(level, text)?;
  }

  let mut events: Vec<[i64; event::WIDTH]> = [0, 1, 1, 2, 2, 2, 3, 4, 4, -1, 5, 99, i64::MIN, 0]
    .into_iter()
    .map(|kind| [kind, NONE, NONE, 0, 0, 0])
    .collect();

  for extents in [0, 7] {
    let counted = RecordingCounts::of(&events, extents, &texts);
    assert_eq!(counted, reference(&events, extents, &texts));
    assert_eq!(counted.events["unknown"], 4);

    assert_eq!(
      serde_json::to_string(&counted).ok(),
      serde_json::to_string(&reference(&events, extents, &texts)).ok()
    );
  }

  events.retain(|row| row[event::KIND] == 2);

  let only = RecordingCounts::of(&events, 0, &TextTable::new());
  assert_eq!(only, reference(&events, 0, &TextTable::new()));

  assert_eq!(
    only.events.keys().collect::<Vec<_>>(),
    ["fixation"],
    "empty kinds are absent"
  );

  assert!(only.texts.is_empty());

  Ok(())
}

#[test]
fn a_large_table_counts_the_same_on_one_thread_and_on_many() -> Result<(), rayon::ThreadPoolBuildError> {
  // Long enough to be counted in pieces on several cores, with a last piece that is not a whole one, and with
  // every kind and two unknown codes mixed through it.
  let events: Vec<[i64; event::WIDTH]> = (0..3 * PARALLEL_ROWS + 5)
    .map(|row| [[0, 1, 2, 2, 3, 4, 1, -1, 7][row % 9], NONE, NONE, 0, 0, 0])
    .collect();

  let expected = reference(&events, 11, &TextTable::new());
  assert_eq!(expected.events.values().sum::<u64>(), events.len() as u64);

  for threads in [1, 2, 8] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
    let counted = pool.install(|| RecordingCounts::of(&events, 11, &TextTable::new()));

    assert_eq!(counted, expected, "{threads} threads");
  }

  Ok(())
}

#[test]
fn the_constructors_leave_every_optional_field_unset() {
  let id = RecordingId::new(
    DatasetId::from_static("demo"),
    SubjectId::new("S01"),
    TaskId::new("reading"),
  );

  assert_eq!(
    (id.dataset.as_str(), id.subject.as_str(), id.task.as_str()),
    ("demo", "S01", "reading")
  );

  assert_eq!((id.session, id.run, id.aggregate), (None, None, false));

  let provenance = Provenance::new("the_data::demo", 3, "S01.mat");

  assert_eq!(
    (provenance.adapter.as_str(), provenance.adapter_version),
    ("the_data::demo", 3)
  );

  assert_eq!(provenance.source, "S01.mat");
  assert!(provenance.omissions.is_empty() && provenance.notes.is_empty());
}
