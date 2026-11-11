//! Containment and masks over the synthetic datasets: excluded or kept extents, fixated and has-samples per unit
//! (fixated absent without eye tracking), NaN per sample as runs, reuse.
//!
//! Expected values are derived by hand from the fixtures' definitions in `the_view::testing`.

use the_ir::EventKind;
use the_store::{Outcome, Store};
use the_view::{Containment, Epoch, Policy, View, nan, run, segment, testing, unit};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// A store in a fresh directory, with every synthetic dataset built and pinned.
fn store() -> Result<(tempfile::TempDir, Store), Box<dyn std::error::Error>> {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::trials(&store, "trials")?;
  testing::reading(&store, "reading")?;
  testing::blocks(&store, "blocks")?;

  Ok((root, store))
}

#[test]
fn an_extent_outside_its_ancestors_is_excluded_by_default_or_kept_and_flagged() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "reading")?;
  let fixations = Epoch::new(EventKind::Fixation, "eeg");

  // Event 23 (a fixation of the last sentence's first word) has its EEG in the previous sentence's buffer.
  let excluded = view.epochs(&fixations)?;

  for recording in excluded.recordings() {
    let report = recording.report();

    assert_eq!(
      (
        report.anchors_with_samples,
        report.outside,
        report.unchecked,
        report.epochs
      ),
      (11, 1, 1, 10),
      "event 23: head outside, tail unchecked, the whole anchor excluded"
    );

    assert!(recording.segments().iter().all(|s| s[segment::EVENT] != 23));
  }

  let kept = view.epochs(&fixations.clone().containment(Containment::Keep))?;
  let recording = &kept.recordings()[0];
  let report = recording.report();

  assert_eq!((report.outside, report.unchecked, report.epochs), (1, 1, 11));

  // Recording 0's segments start at row 0 of the dataset's segments table, so its rows index both. Its head is
  // outside and its tail unchecked: the whole anchor is flagged, both segments.
  let flagged: Vec<[i64; 5]> = (0..recording.segments().len())
    .filter(|&row| recording.is_outside(row))
    .map(|row| recording.segments()[row])
    .collect();

  assert_eq!(
    flagged,
    [[23, 1, 0, 650 + 10, 40], [23, 3, 0, 2150, 30]],
    "span 1 starts at row 650, span 3 at 2,150"
  );

  // Sentences have no gaze extents, so nothing judges where a gaze extent lies: unchecked, not inside.
  let gaze = view.epochs(&Epoch::new(EventKind::Fixation, "gaze"))?;
  let report = gaze.recordings()[0].report();

  assert_eq!((report.outside, report.unchecked, report.epochs), (0, 11, 11));

  // Trials nested in block trials are judged by their block's extent; the blocks themselves have no ancestor. The
  // planted trial 8 of block 1 lies in block 2's rows: outside, its anchor excluded.
  let blocks = View::open(&store, "blocks")?.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let report = blocks.recordings()[0].report();

  assert_eq!(
    (report.outside, report.unchecked, report.epochs),
    (1, 2, 8),
    "two blocks unchecked"
  );

  assert!(blocks.recordings()[0].segments().iter().all(|s| s[segment::EVENT] != 8));

  // No ancestors at all: nothing is judged and nothing flagged unless planted.
  let trials = View::open(&store, "trials")?.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;

  for recording in trials.recordings() {
    assert_eq!((recording.report().outside, recording.report().unchecked), (0, 11));
  }

  Ok(())
}

#[test]
fn fixated_and_has_samples_are_kept_apart_per_unit() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "reading")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
  let masks = view.masks(&epochs, EventKind::Word)?;

  assert!(masks.has_fixated());

  // Words are event rows 1, 2, 4, 8, 9, 11, 14, 18, 20, 21; word w of a sentence is fixated w % 4 times, and word 20
  // once more, whose EEG lies outside its sentence and is excluded.
  let units: Vec<[i64; 4]> = masks
    .selected_units()
    .into_iter()
    .copied()
    .filter(|u| u[unit::RECORDING] == 0)
    .collect();

  assert_eq!(
    units.iter().map(|u| u[unit::EVENT]).collect::<Vec<_>>(),
    [1, 2, 4, 8, 9, 11, 14, 18, 20, 21]
  );

  assert_eq!(
    units.iter().map(|u| u[unit::FIXATIONS]).collect::<Vec<_>>(),
    [0, 1, 2, 0, 1, 2, 3, 0, 1, 1]
  );

  assert_eq!(
    units.iter().map(|u| u[unit::EPOCHS]).collect::<Vec<_>>(),
    [0, 1, 2, 0, 1, 2, 3, 0, 0, 1]
  );

  for report in masks.reports() {
    assert_eq!((report.units, report.fixated, report.with_samples), (10, Some(7), 6));
  }

  // One epoch per word under `First`: the same words have samples.
  let first = view.epochs(&Epoch::new(EventKind::Fixation, "eeg").policy(Policy::First))?;
  let per_word = view.masks(&first, EventKind::Word)?;

  assert_eq!(per_word.reports()[0].with_samples, 6);
  assert_ne!(per_word.key(), masks.key(), "one artifact per epochs view");

  Ok(())
}

#[test]
fn a_dataset_without_eye_tracking_has_no_fixated_mask() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "trials")?;
  let masks = view.masks(&view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?, EventKind::Trial)?;

  assert!(!masks.has_fixated());

  assert!(
    masks.units().iter().all(|u| u[unit::FIXATIONS] == unit::UNKNOWN),
    "absent, not zero"
  );

  for report in masks.reports() {
    assert_eq!(
      (report.units, report.fixated, report.with_samples),
      (12, None, 11),
      "the last trial has no samples"
    );

    assert_eq!((report.epochs_with_nan, report.nan), (0, 0));
  }

  Ok(())
}

#[test]
fn nan_is_masked_per_sample_as_runs_never_per_channel() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "blocks")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let masks = view.masks(&epochs, EventKind::Trial)?;

  // Four channels; NaN at rows 150..160 and 600..700 (all channels) and at row 520, channel 2. Epochs (rows): block 1
  // (0..400), trials 1-3 (100..400), block 2 (400..800), trials 5-6 (500..700), trial 7 (700..800, two extents).
  let expected: [(&[[i64; 2]], [i64; 2]); 8] = [
    (&[[600, 40]], [40, 1600]),
    (&[[200, 40]], [40, 400]),
    (&[], [0, 400]),
    (&[], [0, 400]),
    (&[[482, 1], [800, 400]], [401, 1600]),
    (&[[82, 1]], [1, 400]),
    (&[[0, 400]], [400, 400]),
    (&[], [0, 400]),
  ];

  for (row, (runs, counts)) in expected.iter().enumerate() {
    let got: Vec<[i64; 2]> = masks
      .nan_runs(row)
      .iter()
      .map(|r| [r[run::FIRST], r[run::LEN]])
      .collect();

    assert_eq!((got.as_slice(), masks.nan()[row]), (*runs, *counts), "epoch {row}");

    assert!(
      masks
        .nan_runs(row)
        .iter()
        .all(|r| r[run::EPOCH] == i64::try_from(row).unwrap_or(-1))
    );
  }

  let report = masks.reports()[0];
  assert_eq!((report.epochs_with_nan, report.epochs_all_nan, report.nan), (5, 1, 882));
  assert_eq!(report.elements, 5600);
  assert_eq!(masks.nan().iter().map(|r| r[nan::ELEMENTS]).sum::<i64>(), 5600);

  Ok(())
}

#[test]
fn masks_are_reused_and_read_for_the_selected_recordings() -> TestResult {
  let (_root, store) = store()?;
  let spec = Epoch::new(EventKind::Trial, "eeg");
  let view = View::open(&store, "trials")?;
  let built = view.masks(&view.epochs(&spec)?, EventKind::Trial)?;

  assert_eq!(built.outcome(), Outcome::Created);

  let overt = View::open(&store, "trials")?.tasks(&["overt"])?;
  let narrowed = overt.masks(&overt.epochs(&spec)?, EventKind::Trial)?;

  assert_eq!((narrowed.outcome(), narrowed.key()), (Outcome::Hit, built.key()));
  assert_eq!(narrowed.reports().len(), 1);

  assert!(
    narrowed.selected_units().iter().all(|u| u[unit::RECORDING] == 2),
    "P03 only"
  );

  assert_eq!(narrowed.selected_units().len(), 12);

  // NaN runs depend only on the recordings and the stream: another unit kind or epochs view reads no sample.
  let reading = View::open(&store, "reading")?;

  let words = reading.masks(
    &reading.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?,
    EventKind::Word,
  )?;

  let sentences = reading.masks(
    &reading.epochs(&Epoch::new(EventKind::Sentence, "eeg"))?,
    EventKind::Sentence,
  )?;

  assert_ne!(words.key(), sentences.key());

  assert_eq!(
    reading.nan("eeg")?.outcome(),
    Outcome::Hit,
    "scanned once, for the first masks"
  );

  Ok(())
}
