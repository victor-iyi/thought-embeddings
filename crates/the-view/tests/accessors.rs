//! The accessors a gallery builder reads: a frame's unit, stimulus and subject index, a split's stimuli, names and
//! near-duplicates, and an epoch's word count; on a trial dataset without gaze (KaraOne-shaped) and on readings.

pub mod common;

use common::{TestResult, shared};
use the_ir::{ContentId, EventKind, Level};
use the_view::{Epoch, Protocol, Signal, Split, View, testing, unit_column};

/// The datasets the read-only tests share.
const SHARED: &[(&str, common::Fixture)] = &[
  ("cohort", testing::trial_cohort),
  ("readers", testing::readers),
  ("reading", testing::reading),
];

#[test]
fn a_frame_in_a_fold_names_each_epochs_unit_and_stimulus_as_the_split_numbers_them() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "cohort")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let masks = view.masks(&epochs, EventKind::Trial)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;

  let plain = view.frame(&epochs, &Signal::default())?;
  let frame = plain.clone().fold(&masks, &splits, 0)?;

  assert_ne!(frame.all(), [] as [u32; 0]);

  for &row in frame.all() {
    // Outside a fold an epoch has no unit and no stimulus.
    assert_eq!((plain.unit(row), plain.stimulus(row)), (None, None));

    let Some(unit) = frame.unit(row) else {
      assert_eq!(masks.owner(row as usize), None, "an epoch without a unit has no owner");
      assert_eq!(frame.stimulus(row), None);

      continue;
    };

    assert_eq!(masks.owner(row as usize), Some(unit as usize));

    let stimulus = frame.stimulus(row).ok_or("a unit with a label has a stimulus")?;
    assert_eq!(splits.unit_columns()[unit as usize][unit_column::STIMULUS], stimulus);

    // The stimulus row is the row of the epoch's own content id among the split's sorted stimuli.
    assert_eq!(Some(splits.stimuli()[stimulus as usize]), frame.text(row));
  }

  // A row outside the table is no one's.
  assert_eq!((frame.unit(u32::MAX - 1), frame.stimulus(u32::MAX - 1)), (None, None));

  Ok(())
}

#[test]
fn a_subject_index_is_the_row_of_the_subject_in_the_frame_and_the_split() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "cohort")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
  let frame = view.frame(&epochs, &Signal::default())?;

  assert_eq!(frame.subjects(), splits.subject_names());
  assert_eq!(splits.subject_names(), ["P01", "P02", "P03", "P04", "P05"]);
  assert_eq!(splits.task_names(), ["cued"]);

  for (row, name) in frame.subjects().iter().enumerate() {
    assert_eq!(frame.subject_index(name), u32::try_from(row).ok(), "{name}");
  }

  assert_eq!(frame.subject_index("nobody"), None);
  assert_eq!(frame.subject_index(""), None);

  // An epoch's subject names the same subject whichever way it is looked up.
  let row = *frame.all().first().ok_or("an epoch")?;
  let subject = frame.subject(row).ok_or("a subject")?;
  assert_eq!(frame.subject_index(&frame.subjects()[subject as usize]), Some(subject));

  Ok(())
}

#[test]
fn a_split_lists_its_stimuli_by_content_id_and_each_stimulus_its_near_duplicates() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "readers")?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

  // Every stimulus the units read, sorted by content id.
  let row_of = |s: usize| {
    let id = ContentId::of(Level::Sentence, testing::STIMULI[s]).0;

    splits
      .stimuli()
      .binary_search(&id)
      .map(|row| u32::try_from(row).unwrap_or(u32::MAX))
  };

  assert!(splits.stimuli().windows(2).all(|pair| pair[0] < pair[1]));
  assert_eq!(splits.stimuli().len(), testing::STIMULI.len());

  // The first two stimuli are near-duplicates of each other and of nothing else.
  let (first, second) = (
    row_of(0).map_err(|_| "stimulus 0")?,
    row_of(1).map_err(|_| "stimulus 1")?,
  );

  assert_eq!(splits.near(first), [second]);
  assert_eq!(splits.near(second), [first]);

  for s in 2..testing::STIMULI.len() {
    assert!(
      splits.near(row_of(s).map_err(|_| "a stimulus")?).is_empty(),
      "stimulus {s}"
    );
  }

  assert!(
    splits.near(u32::MAX).is_empty(),
    "a stimulus that does not exist has none"
  );
  assert_eq!(splits.task_names(), ["listen", "read"]);
  assert_eq!(splits.subject_names(), ["S1", "S2", "S3", "S4", "S5", "S6"]);

  Ok(())
}

#[test]
fn a_sentence_epochs_word_count_is_the_words_under_its_sentence() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "reading")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Sentence, "eeg"))?;

  for recording in epochs.recordings() {
    let counts = recording.word_counts()?;
    assert_eq!(counts.len(), recording.len());

    // Counted again, from the events: the words whose parent is the epoch's group event.
    let events = recording.recording().events()?;

    for epoch in 0..recording.len() {
      let group = usize::try_from(recording.epochs()[epoch][the_view::epoch::GROUP])?;

      let expected = events
        .iter()
        .filter(|row| row[the_ir::layout::event::KIND] == EventKind::Word.code())
        .filter(|row| usize::try_from(row[the_ir::layout::event::PARENT]).ok() == Some(group))
        .count();

      assert_eq!(recording.word_count(epoch)? as usize, expected, "epoch {epoch}");
    }

    // The fixture's sentences, in reading order, have 3, 5 and 2 words.
    assert_eq!(&counts[..3], &[3, 5, 2]);
    assert_eq!(recording.word_count(recording.len())?, 0, "no such epoch");
  }

  Ok(())
}

#[test]
fn a_fixation_epoch_counts_the_words_of_its_sentence() -> TestResult {
  use the_ir::layout::{NONE, event};

  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "reading")?;

  // The fixture gives words no extent of their own, so no word-anchored epoch exists; a word epoch's group is
  // already its sentence, the case the sentence test covers.
  for kind in [EventKind::Fixation] {
    let epochs = view.epochs(&Epoch::new(kind, "eeg"))?;
    let mut seen = 0;

    for recording in epochs.recordings() {
      let events = recording.recording().events()?;

      for epoch in 0..recording.len() {
        // Independent of the implementation: climb from the anchor's event to its sentence by hand.
        let mut at = usize::try_from(recording.segments_of(epoch)[0][the_view::segment::EVENT])?;

        while events[at][event::KIND] != EventKind::Sentence.code() {
          assert_ne!(
            events[at][event::PARENT],
            NONE,
            "{kind:?} epoch {epoch} has a sentence above it"
          );
          at = usize::try_from(events[at][event::PARENT])?;
        }

        let expected = events
          .iter()
          .filter(|row| {
            row[event::KIND] == EventKind::Word.code() && usize::try_from(row[event::PARENT]).ok() == Some(at)
          })
          .count();

        assert!(expected > 0, "the fixture's sentences have words");
        assert_eq!(
          recording.word_count(epoch)? as usize,
          expected,
          "{kind:?} epoch {epoch}"
        );
        seen += 1;
      }
    }

    assert!(seen > 0, "{kind:?} epochs exist");
  }

  Ok(())
}

#[test]
fn an_epoch_with_no_sentence_above_it_has_no_words() -> TestResult {
  let fixtures = shared(SHARED)?;

  // Trials (KaraOne-shaped) have no words at all: unknown, not a count.
  let view = View::open(&fixtures.1, "cohort")?;
  let trials = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let recording = trials.recording(0).ok_or("a recording")?;
  assert_eq!(recording.word_counts()?.len(), recording.len());
  assert!(recording.word_counts()?.iter().all(|&count| count == 0));

  Ok(())
}

#[test]
fn the_word_counts_are_computed_once_and_shared() -> TestResult {
  let fixtures = shared(SHARED)?;
  let view = View::open(&fixtures.1, "reading")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Sentence, "eeg"))?;
  let recording = epochs.recording(0).ok_or("a recording")?;

  assert!(std::sync::Arc::ptr_eq(
    &recording.word_counts()?,
    &recording.word_counts()?
  ));

  Ok(())
}
