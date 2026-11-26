//! Tests of the view suite's dataset: what its shape counts, and that the dataset on disk holds exactly that.

use the::ir::EventKind;
use the::view::Epoch;

use super::*;
use crate::testing::TestResult;

/// The quick dataset, written under a temporary folder; keep the folder as long as the dataset is used.
fn readers() -> Result<(tempfile::TempDir, Readers), Box<dyn std::error::Error>> {
  let root = crate::testing::scratch()?;
  let scratch = Scratch::under(Some(root.path().to_path_buf()));
  let readers = Readers::write(&scratch, Shape::QUICK)?;

  Ok((root, readers))
}

#[test]
fn the_quick_shape_counts_what_its_sentences_hold() {
  let shape = Shape::QUICK;

  // Four subjects in two tasks, each reading four sentences of five words.
  assert_eq!((shape.recordings(), shape.stimuli()), (8, 6));
  assert_eq!((shape.sentences_read(), shape.words_read()), (32, 160));

  // Words 1, 2 and 3 of a sentence are looked at once, twice and three times; words 0 and 4 never.
  assert_eq!((shape.fixated_words(), shape.fixations()), (96, 192));
  assert_eq!(shape.windows(), 192, "every window fits in a sentence of five words");

  // 200 rows of 2 channels per sentence; the fixations cover 8 + 18 + 28 of those rows.
  assert_eq!(shape.sample_bytes(), 32 * 200 * 2 * 4);
  assert_eq!(shape.fixation_bytes(), 32 * 54 * 2 * 4);

  // The second sentence of each recording has 10 NaN rows, 8 of them inside word 1's one fixation.
  assert_eq!((shape.nan_runs(), shape.nan_samples()), (8, 160));
  assert_eq!(shape.nan_samples_in_fixations(), 128);
}

#[test]
fn a_window_that_would_leave_its_sentence_makes_no_epoch() {
  let shape = Shape::FULL;

  // The last two fixations on the last word, onsets 612 and 624 of 640 rows, have no room for 40 rows after.
  assert_eq!(shape.fixations(), shape.sentences_read() * 24);
  assert_eq!(shape.windows(), shape.sentences_read() * 22);
}

#[test]
fn the_tasks_share_half_of_what_they_read() {
  let shape = Shape::QUICK;
  let script = Script::new(shape.stimuli(), shape.words);

  let read: Vec<&str> = shape.read_in(0, &script).iter().map(|s| s.text.as_str()).collect();
  let listened: Vec<&str> = shape.read_in(1, &script).iter().map(|s| s.text.as_str()).collect();

  assert_eq!((read.len(), listened.len()), (4, 4));
  assert_eq!(read[2..], listened[..2]);
  assert!(!read[..2].iter().any(|text| listened.contains(text)));
}

#[test]
fn the_dataset_on_disk_holds_every_epoch_and_nan_run_the_shape_counts() -> TestResult {
  let (_root, readers) = readers()?;
  let shape = Shape::QUICK;

  // Opening checks the sentence epochs: one per sentence read.
  let view = readers.opened()?;

  assert_eq!(
    view.epochs(&Epoch::new(EventKind::Fixation, STREAM))?.len(),
    shape.fixations()
  );

  let nan = view.nan(STREAM)?;
  let runs: u64 = nan.reports().iter().map(|report| report.runs).sum();
  let samples: u64 = nan.reports().iter().map(|report| report.nan).sum();

  assert_eq!((runs, samples), (shape.nan_runs(), shape.nan_samples()));

  assert!(
    readers.note().starts_with("view: 8 recordings (4 subjects in 2 tasks)"),
    "{}",
    readers.note()
  );

  Ok(())
}

#[test]
fn a_fresh_view_finds_the_dataset_but_none_of_the_views_made_before() -> TestResult {
  let (_root, readers) = readers()?;
  let spec = Epoch::new(EventKind::Fixation, STREAM);

  let first = readers.opened()?.epochs(&spec)?;

  assert_eq!(first.outcome(), Outcome::Created);
  assert_eq!(readers.opened()?.epochs(&spec)?.outcome(), Outcome::Hit);

  let again = readers.fresh()?.epochs(&spec)?;

  assert_eq!(
    again.outcome(),
    Outcome::Created,
    "the garbage collection removed the epochs"
  );

  assert_eq!(again.key(), first.key());

  assert!(
    readers
      .store()
      .pinned(&dataset_pin(&const { the::ir::DatasetId::from_static(DATASET) }))?
      .is_some(),
    "the dataset is still pinned"
  );

  Ok(())
}
