//! The sized `cohort` dataset: every count follows from its size, every sample is where the size says, and two
//! sizes are two datasets.

pub mod common;

use common::{TestResult, view_outputs};
use the_ir::{EventKind, IrError, StreamKind};
use the_store::{Outcome, Store};
use the_view::testing::{self, CohortSize, cohort};
use the_view::{Epoch, Protocol, Split, View, unit};

#[test]
fn every_count_of_a_cohort_follows_from_its_size() -> TestResult {
  for size in [
    CohortSize::SMALL,
    CohortSize {
      subjects: 5,
      sentences: 9,
      words: 7,
      channels: 3,
    },
  ] {
    let root = testing::tempdir()?;
    let store = Store::open(root.path().join("store"))?;
    cohort(&store, "cohort", size)?;

    let view = View::open(&store, "cohort")?;
    let index = view.dataset().index();

    assert_eq!(view.stream(StreamKind::Neural)?, CohortSize::STREAM);
    assert_eq!(index.recordings.len(), size.recordings());
    assert_eq!(index.subjects.len(), size.subjects);
    assert_eq!(index.tasks, ["listen", "read"]);
    assert_eq!(
      index.texts["sentence"],
      size.stimuli() as u64,
      "the tasks share half their sentences"
    );

    for (ordinal, entry) in index.recordings.iter().enumerate() {
      let stream = &entry.streams[0];

      assert_eq!(entry.id.subject, *format!("P{:06}", ordinal / 2 + 1));
      assert_eq!(entry.id.task, CohortSize::TASKS[ordinal % 2]);
      assert_eq!(stream.channels, size.channels as u64);
      assert_eq!(stream.rows, (size.sentences * size.sentence_rows()) as u64);
      assert_eq!(entry.events["sentence"], size.sentences as u64);
      assert_eq!(entry.events["word"], (size.sentences * size.words) as u64);
      assert_eq!(
        entry.events["fixation"],
        (size.sentences * size.fixations_in_a_sentence()) as u64
      );
    }

    // One epoch per sentence and one per fixation, each of the rows the size gives it.
    let sentences = view.epochs(&Epoch::new(EventKind::Sentence, CohortSize::STREAM))?;
    let fixations = view.epochs(&Epoch::new(EventKind::Fixation, CohortSize::STREAM))?;

    assert_eq!(sentences.len(), size.recordings() * size.sentences);
    assert_eq!(
      fixations.len(),
      size.recordings() * size.sentences * size.fixations_in_a_sentence()
    );

    // Each recording has the NaN rows of its sentences at positions 1, 5, 9, ...: every channel of each.
    let nan = view.nan(CohortSize::STREAM)?;
    let with_nan = (0..size.sentences)
      .filter(|&position| CohortSize::has_nan(position))
      .count();

    for report in nan.reports() {
      assert_eq!(
        report.nan,
        (with_nan * CohortSize::NAN_ROWS.len() * size.channels) as u64
      );
      assert_eq!(report.runs, with_nan as u64, "one run per such sentence");
    }

    // Every word is a unit; the ones looked at have epochs.
    let masks = view.masks(&fixations, EventKind::Word)?;
    let fixated = (0..size.words)
      .filter(|&word| CohortSize::fixations_on(word) > 0)
      .count();

    assert_eq!(masks.units().len(), size.recordings() * size.sentences * size.words);

    assert_eq!(
      masks.units().iter().filter(|row| row[unit::EPOCHS] > 0).count(),
      size.recordings() * size.sentences * fixated
    );

    // Enough subjects for a split that leaves one out: a fold per subject.
    let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

    assert_eq!(splits.folds().len(), size.subjects);
  }

  Ok(())
}

#[test]
fn every_sample_of_a_cohort_is_where_its_size_says() -> TestResult {
  let size = CohortSize {
    subjects: 2,
    sentences: 6,
    words: 4,
    channels: 3,
  };

  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  cohort(&store, "cohort", size)?;

  let view = View::open(&store, "cohort")?;
  let sentences = view.epochs(&Epoch::new(EventKind::Sentence, CohortSize::STREAM))?;
  let mut seen = 0;

  for index in 0..sentences.len() {
    let (recording, epoch) = sentences.epoch(index).ok_or("an epoch per index")?;
    let (ordinal, position) = (recording.position(), epoch);
    let segments = recording.segments_of(epoch);

    assert_eq!(segments.len(), 1, "a sentence is one span");

    let samples = recording.samples(&segments[0])?;

    assert_eq!(samples.len(), size.sentence_rows() * size.channels);

    for (row, values) in samples.chunks_exact(size.channels).enumerate() {
      let missing = CohortSize::has_nan(position) && CohortSize::NAN_ROWS.contains(&row);

      for (channel, value) in values.iter().enumerate() {
        let expected = CohortSize::sample(ordinal, position * size.sentence_rows() + row, channel);

        assert!(
          if missing {
            value.is_nan()
          } else {
            value.to_bits() == expected.to_bits()
          },
          "recording {ordinal}, sentence {position}, row {row}, channel {channel}: {value}"
        );
      }
    }

    seen += 1;
  }

  assert_eq!(seen, size.recordings() * size.sentences);

  // Neighbouring samples differ, so a read one row or one channel off would have shown above.
  assert_ne!(CohortSize::sample(0, 0, 0), CohortSize::sample(0, 1, 0));
  assert_ne!(CohortSize::sample(0, 0, 0), CohortSize::sample(0, 0, 1));
  assert_ne!(CohortSize::sample(0, 0, 0), CohortSize::sample(1, 0, 0));

  // A text is its stimulus's words, and no two stimuli share one.
  assert_eq!(size.text(3), "s3w0 s3w1 s3w2 s3w3");
  assert_eq!((size.stimulus(0, 2), size.stimulus(1, 2)), (2, 5));

  // The index lists the recordings in the order they were written, so a position there is an ordinal here.
  let subjects = CohortSize {
    subjects: 12,
    sentences: 2,
    words: 2,
    channels: 1,
  };
  cohort(&store, "ordered", subjects)?;

  let ordered = View::open(&store, "ordered")?;
  let listed: Vec<(String, String)> = ordered
    .dataset()
    .index()
    .recordings
    .iter()
    .map(|entry| (entry.id.subject.to_string(), entry.id.task.to_string()))
    .collect();

  let written: Vec<(String, String)> = (1..=12)
    .flat_map(|subject| CohortSize::TASKS.map(|task| (format!("P{subject:06}"), task.to_owned())))
    .collect();

  assert_eq!(listed, written);

  Ok(())
}

#[test]
fn two_sizes_under_one_id_are_two_datasets_and_one_size_is_built_once() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  let larger = CohortSize {
    sentences: 6,
    ..CohortSize::SMALL
  };

  let small = cohort(&store, "cohort", CohortSize::SMALL)?;
  let published = store.keys()?.len();

  assert_eq!(cohort(&store, "cohort", CohortSize::SMALL)?, small);
  assert_eq!(store.keys()?.len(), published, "the same size again publishes nothing");

  let large = cohort(&store, "cohort", larger)?;

  assert_ne!(large, small);
  assert_eq!(
    store.keys()?.len(),
    2 * published,
    "another size is another set of recordings and another index"
  );
  assert_eq!(
    View::open(&store, "cohort")?.dataset().index().recordings[0].events["sentence"],
    6
  );

  // The views of one size are found again when it is pinned again.
  cohort(&store, "cohort", CohortSize::SMALL)?;

  let spec = Epoch::new(EventKind::Sentence, CohortSize::STREAM);

  assert_eq!(View::open(&store, "cohort")?.epochs(&spec)?.outcome(), Outcome::Created);
  assert_eq!(View::open(&store, "cohort")?.epochs(&spec)?.outcome(), Outcome::Hit);
  assert_eq!(view_outputs(&store)?.len(), 1);

  for refused in [
    CohortSize {
      subjects: 0,
      ..CohortSize::SMALL
    },
    CohortSize {
      sentences: 1,
      ..CohortSize::SMALL
    },
    CohortSize {
      words: 1,
      ..CohortSize::SMALL
    },
    CohortSize {
      channels: 0,
      ..CohortSize::SMALL
    },
  ] {
    let built = cohort(&store, "refused", refused);

    assert!(matches!(built, Err(IrError::Invalid { .. })), "{refused:?}: {built:?}");
  }

  Ok(())
}

#[test]
fn a_garbage_collection_keeps_the_recordings_of_a_pinned_fixture() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  cohort(&store, "cohort", CohortSize::SMALL)?;

  let view = View::open(&store, "cohort")?;
  let made = view.epochs(&Epoch::new(EventKind::Sentence, CohortSize::STREAM))?.key();
  let recordings: Vec<_> = view
    .dataset()
    .index()
    .recordings
    .iter()
    .map(|entry| entry.key)
    .collect();

  drop(view);

  // No minimum age, applied: everything a pin does not reach goes. The dataset is pinned, and its index names its
  // recordings as inputs, so they stay; the epochs are reached by no pin, so they go.
  let report = store.gc(the_store::GcOptions {
    apply: true,
    min_age: std::time::Duration::ZERO,
    ..the_store::GcOptions::default()
  })?;

  assert!(report.unreachable.contains(&made), "the view's epochs were collected");
  assert!(!store.contains(&made));
  assert!(
    recordings.iter().all(|key| store.contains(key)),
    "a recording was collected"
  );

  // The dataset still opens, and its views are built again.
  let again = View::open(&store, "cohort")?.epochs(&Epoch::new(EventKind::Sentence, CohortSize::STREAM))?;

  assert_eq!((again.key(), again.outcome()), (made, Outcome::Created));

  Ok(())
}
