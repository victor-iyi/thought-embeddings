//! Containment and masks over the synthetic datasets: excluded or kept extents, fixated and has-samples per unit
//! (fixated absent without eye tracking), NaN per sample as runs, each epoch's unit and each unit's epochs, reuse.
//!
//! Expected values are derived by hand from the fixtures' definitions in `the_view::testing`; a change to what the
//! producer writes fails them and must bump `MASKS_VERSION`.

pub mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{Fixture, Scratch, TestResult, on_threads, scratch, view_outputs, within};
use the_ir::EventKind;
use the_store::Outcome;
use the_view::{
  Containment, Epoch, Masks, Policy, Protocol, Role, Split, View, ViewError, epoch, nan, run, segment, testing, unit,
};

/// The synthetic datasets the masks are tested on, by the id each is pinned under.
const DATASETS: [(&str, Fixture); 4] = [
  ("trials", testing::trials),
  ("reading", testing::reading),
  ("blocks", testing::blocks),
  ("dropouts", testing::dropouts),
];

/// A store of [`DATASETS`] in a fresh directory, for a test that counts artifacts or asserts an outcome.
fn store() -> Result<Scratch, Box<dyn std::error::Error>> {
  scratch(&DATASETS)
}

/// The store of [`DATASETS`] shared by the tests that only read what views hold.
fn shared() -> Result<Arc<Scratch>, Box<dyn std::error::Error>> {
  common::shared(&DATASETS)
}

/// A count or index as a table value.
fn int(value: usize) -> i64 {
  i64::try_from(value).unwrap_or(i64::MAX)
}

/// A table value as an index.
fn index(value: i64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}

/// Recording `position`'s units in `masks`, one column of them.
fn column(masks: &Masks, position: usize, column: usize) -> Vec<i64> {
  masks.units_of(position).iter().map(|row| row[column]).collect()
}

#[test]
fn an_extent_outside_its_ancestors_is_excluded_by_default_or_kept_and_flagged() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "reading")?;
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

  // The same in both recordings, the second of which does not start at row 0 of the dataset's segments table: its
  // head is outside and its tail unchecked, so the whole anchor is flagged, both segments.
  for recording in kept.recordings() {
    let report = recording.report();
    assert_eq!((report.outside, report.unchecked, report.epochs), (1, 1, 11));

    let flagged: Vec<[i64; 5]> = (0..recording.len())
      .flat_map(|epoch| {
        let segments = recording.segments_of(epoch);

        (0..segments.len())
          .filter(move |&index| recording.is_outside(epoch, index))
          .map(move |index| segments[index])
      })
      .collect();

    assert_eq!(
      flagged,
      [[23, 1, 0, 650 + 10, 40], [23, 3, 0, 2150, 30]],
      "span 1 starts at row 650, span 3 at 2,150"
    );
  }

  // Sentences have no gaze extents, so nothing judges where a gaze extent lies: unchecked, not inside.
  let gaze = view.epochs(&Epoch::new(EventKind::Fixation, "gaze"))?;
  let report = gaze.recording(0).ok_or("a recording")?.report();

  assert_eq!((report.outside, report.unchecked, report.epochs), (0, 11, 11));

  // Trials nested in block trials are judged by their block's extent; the blocks themselves have no ancestor. The
  // planted trial 8 of block 1 lies in block 2's rows: outside, its anchor excluded.
  let blocks = View::open(store, "blocks")?.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let recording = blocks.recording(0).ok_or("a recording")?;
  let report = recording.report();

  assert_eq!(
    (report.outside, report.unchecked, report.epochs),
    (1, 2, 8),
    "two blocks unchecked"
  );

  assert!(recording.segments().iter().all(|s| s[segment::EVENT] != 8));

  // No ancestors at all: nothing is judged and nothing flagged unless planted.
  let trials = View::open(store, "trials")?.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;

  for recording in trials.recordings() {
    assert_eq!((recording.report().outside, recording.report().unchecked), (0, 11));
  }

  Ok(())
}

#[test]
fn fixated_and_has_samples_are_kept_apart_per_unit() -> TestResult {
  let fixtures = shared()?;
  let view = View::open(&fixtures.1, "reading")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
  let masks = view.masks(&epochs, EventKind::Word)?;

  assert!(masks.has_fixated());

  // Words are event rows 1, 2, 4, 8, 9, 11, 14, 18, 20, 21; word w of a sentence is fixated w % 4 times, and word 20
  // once more, whose EEG lies outside its sentence and is excluded. Both recordings read the same sentences.
  for position in 0..2 {
    assert_eq!(
      column(&masks, position, unit::EVENT),
      [1, 2, 4, 8, 9, 11, 14, 18, 20, 21]
    );

    assert_eq!(
      column(&masks, position, unit::FIXATIONS),
      [0, 1, 2, 0, 1, 2, 3, 0, 1, 1]
    );

    assert_eq!(column(&masks, position, unit::EPOCHS), [0, 1, 2, 0, 1, 2, 3, 0, 0, 1]);

    assert!(
      masks
        .units_of(position)
        .iter()
        .all(|row| row[unit::RECORDING] == int(position))
    );

    assert_eq!(masks.unit_range(position), position * 10..position * 10 + 10);
  }

  assert!(masks.units_of(2).is_empty(), "no third recording");

  for report in masks.reports() {
    assert_eq!((report.units, report.fixated, report.with_samples), (10, Some(7), 6));
  }

  assert_eq!(masks.report(1), masks.reports().get(1).copied());
  assert!(masks.report(2).is_none());

  // One epoch per word under `First`: the same words have samples.
  let first = view.epochs(&Epoch::new(EventKind::Fixation, "eeg").policy(Policy::First))?;
  let per_word = view.masks(&first, EventKind::Word)?;

  assert_eq!(per_word.reports()[0].with_samples, 6);
  assert_ne!(per_word.key(), masks.key(), "one artifact per epochs view");

  Ok(())
}

#[test]
fn each_epoch_names_its_unit_and_each_unit_lists_its_epochs() -> TestResult {
  let fixtures = shared()?;
  let view = View::open(&fixtures.1, "reading")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;

  // Fixation epochs are in word order: one of word 2, two of word 4, one of word 9, two of word 11, three of word 14
  // and one of word 21. Words are units 0 to 9 of a recording, in event order (1, 2, 4, 8, 9, 11, 14, 18, 20, 21).
  let words = view.masks(&epochs, EventKind::Word)?;
  let owners = [1, 2, 2, 4, 5, 5, 6, 6, 6, 9];
  let listed: [&[i64]; 10] = [&[], &[0], &[1, 2], &[], &[3], &[4, 5], &[6, 7, 8], &[], &[], &[9]];

  for selected in 0..2 {
    let recording = epochs.recording(selected).ok_or("two recordings")?;
    let first = recording.row(0);

    assert_eq!(first, selected * 10, "ten epochs in each recording");

    for (epoch, owner) in owners.iter().enumerate() {
      assert_eq!(
        words.owner(recording.row(epoch)),
        Some(selected * 10 + owner),
        "recording {selected} epoch {epoch}"
      );
    }

    for (unit, epochs_of_unit) in listed.iter().enumerate() {
      let expected: Vec<i64> = epochs_of_unit.iter().map(|epoch| epoch + int(first)).collect();

      assert_eq!(
        words.epochs_of(selected * 10 + unit),
        expected,
        "recording {selected} unit {unit}"
      );
    }
  }

  assert_eq!(words.owner(20), None, "past the table");
  assert!(words.epochs_of(20).is_empty(), "past the table");

  // The same epochs under sentences (event rows 0, 7 and 19): a unit two levels above the anchors.
  let sentences = view.masks(&epochs, EventKind::Sentence)?;
  let by_sentence: [&[i64]; 3] = [&[0, 1, 2], &[3, 4, 5, 6, 7, 8], &[9]];

  for (unit, expected) in by_sentence.iter().enumerate() {
    assert_eq!(sentences.epochs_of(unit), *expected);

    assert!(
      expected
        .iter()
        .all(|&epoch| sentences.owner(index(epoch)) == Some(unit))
    );
  }

  assert_eq!(column(&sentences, 0, unit::EPOCHS), [3, 6, 1]);

  // A unit kind no anchor lies under: every unit exists, none has an epoch, no epoch has a unit.
  let trials = view.masks(&epochs, EventKind::Trial)?;
  assert!(trials.units().is_empty() && (0..epochs.len()).all(|row| trials.owner(row).is_none()));

  Ok(())
}

#[test]
fn a_fold_s_members_are_rows_of_the_masks_units_and_lead_to_their_epochs() -> TestResult {
  let (_root, store) = scratch(&[("readers", testing::readers)])?;
  let view = View::open(&store, "readers")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Sentence, "eeg"))?;
  let masks = view.masks(&epochs, EventKind::Sentence)?;
  let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;

  // The two tables list the same units in the same order: every sentence event of every recording.
  assert_eq!(masks.units().len(), splits.unit_rows().len());

  for (mask, split) in masks.units().iter().zip(splits.unit_rows()) {
    assert_eq!([mask[unit::RECORDING], mask[unit::EVENT]], *split);
  }

  // So a member of a fold names its epochs: each is in the member's recording, anchored at the member's event.
  let members = splits.members(0);
  let rows = epochs.recordings();
  let mut found = 0;

  for role in Role::ALL {
    for &member in members.role(role) {
      let unit = masks.units()[member as usize];
      let listed = masks.epochs_of(member as usize);

      assert_eq!(
        int(listed.len()),
        unit[unit::EPOCHS],
        "a member with neural samples has an epoch"
      );

      assert_eq!(listed.len(), 1, "one sentence, one epoch");

      for &row in listed {
        let (recording, local) = epochs.at_row(index(row)).ok_or("a row of a selected recording")?;
        assert_eq!(int(recording.position()), unit[unit::RECORDING]);
        assert_eq!(recording.epochs()[local][epoch::GROUP], unit[unit::EVENT]);
        assert_eq!(masks.owner(index(row)), Some(member as usize));
        assert_eq!(masks.owner_of(&recording, local), Some(member as usize));

        found += 1;
      }
    }
  }

  assert_eq!(found, 49, "6 subjects x 8 sentences with EEG, and S1's one more");
  assert_eq!(rows.len(), 13);

  // Narrowed to one task, a unit's epochs are still rows of the dataset's table, not of the view: each leads to its
  // recording's epochs where that recording is selected, and nowhere where it is not.
  let listen = View::open(&store, "readers")?.tasks(&["listen"])?;
  let narrowed = listen.epochs(&Epoch::new(EventKind::Sentence, "eeg"))?;

  let selected: Vec<i64> = narrowed
    .recordings()
    .iter()
    .map(|recording| int(recording.position()))
    .collect();

  assert_eq!(selected.len(), 6, "one `listen` recording per subject");
  assert_eq!(narrowed.key(), epochs.key(), "the same artifact");

  let mut reached = 0;

  for (row, unit) in masks.units().iter().enumerate() {
    for &listed in masks.epochs_of(row) {
      let Some((recording, local)) = narrowed.at_row(index(listed)) else {
        assert!(!selected.contains(&unit[unit::RECORDING]), "unit {row}");
        assert_eq!(narrowed.index_of(index(listed)), None);

        continue;
      };

      assert_eq!(int(recording.position()), unit[unit::RECORDING]);
      assert_eq!(recording.epochs()[local][epoch::GROUP], unit[unit::EVENT]);
      assert_eq!(recording.row(local), index(listed));
      assert_eq!(masks.owner_of(&recording, local), Some(row));

      // The view's own index of that epoch, and back to the row.
      let over_view = narrowed.index_of(index(listed)).ok_or("selected")?;
      assert_eq!(narrowed.row(over_view), Some(index(listed)));

      reached += 1;
    }
  }

  assert_eq!(reached, 24, "6 subjects x 4 sentences heard with EEG");
  assert_eq!(narrowed.len(), 24);

  Ok(())
}

#[test]
fn a_dataset_without_eye_tracking_has_no_fixated_mask() -> TestResult {
  let fixtures = shared()?;
  let view = View::open(&fixtures.1, "trials")?;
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
  let fixtures = shared()?;
  let view = View::open(&fixtures.1, "blocks")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  let masks = view.masks(&epochs, EventKind::Trial)?;
  let recording = epochs.recording(0).ok_or("a recording")?;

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

    // The same through the recording's own epochs.
    assert_eq!(masks.nan_of(&recording, row), Some(*counts));
    assert_eq!(masks.nan_runs_of(&recording, row), Some(masks.nan_runs(row)));
  }

  assert_eq!(masks.runs().len(), 6, "every run, in order");

  assert!(
    masks.nan_runs(8).is_empty() && masks.nan_of(&recording, 8).is_none(),
    "past the table"
  );

  let report = masks.reports()[0];
  assert_eq!((report.epochs_with_nan, report.epochs_all_nan, report.nan), (5, 1, 882));
  assert_eq!(report.elements, 5600);
  assert_eq!(masks.nan().iter().map(|r| r[nan::ELEMENTS]).sum::<i64>(), 5600);

  Ok(())
}

#[test]
fn nan_read_through_a_narrowed_view_is_the_recording_s_own() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;
  let spec = Epoch::new(EventKind::Trial, "eeg");

  // Three recordings of three trials of 20 rows and 2 channels. NaN: none in the first; row 25 (both channels) in
  // the second; row 5, channel 1, and rows 40..60 in the third, which alone did task `move`.
  let all = View::open(store, "dropouts")?;
  let masks = all.masks(&all.epochs(&spec)?, EventKind::Trial)?;

  assert_eq!(
    masks.nan(),
    [
      [0, 40],
      [0, 40],
      [0, 40],
      [0, 40],
      [2, 40],
      [0, 40],
      [1, 40],
      [0, 40],
      [40, 40]
    ]
  );

  assert_eq!(masks.runs(), [[4, 10, 2], [6, 11, 1], [8, 0, 40]]);

  // Narrowed to the third recording, the view's epochs are numbered from 0 and the table's rows are not.
  let moved = View::open(store, "dropouts")?.tasks(&["move"])?;
  let epochs = moved.epochs(&spec)?;
  let narrowed = moved.masks(&epochs, EventKind::Trial)?;
  let recording = epochs.recording(0).ok_or("one recording")?;

  assert_eq!((epochs.len(), recording.position(), recording.row(0)), (3, 2, 6));
  assert_eq!(narrowed.key(), masks.key(), "the same artifact");

  assert_eq!(narrowed.nan_of(&recording, 0), Some([1, 40]));
  assert_eq!(narrowed.nan_of(&recording, 1), Some([0, 40]));
  assert_eq!(narrowed.nan_of(&recording, 2), Some([40, 40]));
  assert_eq!(narrowed.nan_of(&recording, 3), None, "no fourth epoch");

  assert_eq!(narrowed.nan_runs_of(&recording, 0), Some(&[[6, 11, 1]][..]));
  assert_eq!(narrowed.nan_runs_of(&recording, 1), Some(&[][..]));
  assert_eq!(narrowed.nan_runs_of(&recording, 2), Some(&[[8, 0, 40]][..]));

  // What indexing the table by the view's own numbers would have read: the first recording's rows, without NaN.
  assert_eq!(narrowed.nan()[0], [0, 40]);

  assert_eq!(narrowed.reports().len(), 1);

  assert_eq!(
    narrowed.report(recording.position()),
    narrowed.reports().first().copied()
  );

  let report = narrowed.reports()[0];
  assert_eq!((report.epochs_with_nan, report.epochs_all_nan, report.nan), (2, 1, 41));

  // Epochs of another view are refused, not read by their numbers.
  let onset = moved.epochs(&spec.clone().onset(0, 100_000_000))?;
  let other = onset.recording(0).ok_or("one recording")?;

  assert_eq!(narrowed.nan_of(&other, 0), None);
  assert_eq!(narrowed.nan_runs_of(&other, 0), None);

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

  // The same rows without a vector of references: each selected recording's position and its slice of the table.
  let selected: Vec<(usize, usize)> = narrowed
    .selected()
    .map(|(position, units)| (position, units.len()))
    .collect();

  assert_eq!(selected, [(2, 12)]);

  assert_eq!(
    built.selected().map(|(position, _)| position).collect::<Vec<_>>(),
    [0, 1, 2]
  );

  assert!(std::ptr::eq(
    narrowed.units_of(2),
    narrowed.selected().next().ok_or("one")?.1
  ));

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

#[test]
fn asking_a_view_again_returns_the_masks_it_already_opened() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "blocks")?;
  let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;

  let first = view.masks(&epochs, EventKind::Trial)?;
  let again = view.masks(&epochs, EventKind::Trial)?;

  assert_eq!((first.outcome(), again.outcome()), (Outcome::Created, Outcome::Hit));
  assert!(std::ptr::eq(first.units(), again.units()), "the same mapped table");
  assert!(std::ptr::eq(first.runs(), again.runs()));

  let apart = View::open(&store, "blocks")?;
  let other = apart.masks(&apart.epochs(&Epoch::new(EventKind::Trial, "eeg"))?, EventKind::Trial)?;

  assert!(
    !std::ptr::eq(first.units(), other.units()),
    "another `View` opens its own"
  );

  assert_eq!(first.units(), other.units());

  Ok(())
}

#[test]
fn epochs_of_another_dataset_are_refused_before_any_work() -> TestResult {
  let (_root, store) = store()?;
  let spec = Epoch::new(EventKind::Trial, "eeg");
  let trials = View::open(&store, "trials")?;
  let blocks = View::open(&store, "blocks")?;
  let of_trials = trials.epochs(&spec)?;
  let of_blocks = blocks.epochs(&spec)?;
  let before = store.keys()?.len();

  // `trials` has three recordings and `blocks` one: either way round, rows would be read as another dataset's.
  for (view, epochs) in [(&blocks, &of_trials), (&trials, &of_blocks)] {
    let refused = view.masks(epochs, EventKind::Trial);
    assert!(matches!(&refused, Err(ViewError::Request(_))), "{:?}", refused.err());
  }

  assert_eq!(store.keys()?.len(), before, "nothing was scanned or published");

  // Another `View` of the same dataset is the same dataset.
  let again = View::open(&store, "trials")?.tasks(&["cued"])?;
  assert!(again.masks(&of_trials, EventKind::Trial).is_ok());

  Ok(())
}

#[test]
fn masks_are_the_same_bytes_on_one_thread_as_on_every_core() -> TestResult {
  let asked = [
    ("reading", EventKind::Fixation, EventKind::Word),
    ("reading", EventKind::Fixation, EventKind::Sentence),
    ("blocks", EventKind::Trial, EventKind::Trial),
    ("dropouts", EventKind::Trial, EventKind::Trial),
  ];

  // Every view artifact's content hash (epochs, NaN runs per recording and per dataset, masks) after each of `asked`
  // is built in a fresh store on a pool of `threads`.
  let build = |threads: usize| -> Result<_, Box<dyn std::error::Error>> {
    let (_root, store) = store()?;

    on_threads(threads, || -> Result<(), ViewError> {
      for (dataset, anchor, unit) in asked {
        let view = View::open(&store, dataset)?;
        let masks = view.masks(&view.epochs(&Epoch::new(anchor, "eeg"))?, unit)?;

        assert_eq!(masks.outcome(), Outcome::Created);
      }

      Ok(())
    })??;

    view_outputs(&store)
  };

  let alone = build(1)?;
  let masks = alone.iter().filter(|(kind, _, _)| kind == "view.masks").count();

  assert_eq!(masks, asked.len(), "a masks artifact per request");
  assert_eq!(alone, build(8)?);

  Ok(())
}

#[test]
fn views_asked_for_from_parallel_loops_finish() -> TestResult {
  use rayon::prelude::*;

  // Each round builds into a fresh store, so the builds themselves (epochs, the NaN scan with its artifact per
  // recording, masks) run inside the loop, from threads that also wait on each other's tables. A lock held across
  // parallel work would hang a round, and the deadline turns that into a failure.
  within(Duration::from_secs(120), || {
    let pool = rayon::ThreadPoolBuilder::new()
      .num_threads(4)
      .build()
      .map_err(|e| e.to_string())?;

    for _ in 0..4 {
      let (_root, store) = store().map_err(|e| e.to_string())?;

      pool.install(|| -> Result<(), String> {
        let view = View::open(&store, "reading").map_err(|e| e.to_string())?;

        let asked = [
          (EventKind::Fixation, EventKind::Word),
          (EventKind::Fixation, EventKind::Sentence),
          (EventKind::Sentence, EventKind::Sentence),
          (EventKind::Fixation, EventKind::Word),
        ];

        // Every job asks for the same NaN runs, two of them for the same epochs and masks.
        let counted: Vec<(usize, u64)> = asked
          .par_iter()
          .map(|&(anchor, unit)| {
            let epochs = view.epochs(&Epoch::new(anchor, "eeg")).map_err(|e| e.to_string())?;
            let masks = view.masks(&epochs, unit).map_err(|e| e.to_string())?;
            let nan = view.nan("eeg").map_err(|e| e.to_string())?;

            Ok((
              epochs.len(),
              masks.reports().iter().map(|r| r.units).sum::<u64>() + nan.reports()[0].nan,
            ))
          })
          .collect::<Result<_, String>>()?;

        if counted != [(20, 20), (20, 6), (6, 6), (20, 20)] {
          return Err(format!("epochs and units {counted:?}"));
        }

        Ok(())
      })?;
    }

    Ok(())
  })
}
