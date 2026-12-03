//! Epochs over the synthetic datasets: samples equal THE-IR's, policies, windows, features, refusals, reuse.
//!
//! The pinned tables below are derived by hand from the fixtures' definitions in `the_view::testing`, not copied from
//! output; a change to what the producer writes fails them and must bump `EPOCHS_VERSION`.

pub mod common;

use std::sync::Arc;

use common::{Fixture, Scratch, TestResult, on_threads, scratch, view_outputs};
use the_ir::layout::extent;
use the_ir::{Capability, DatasetId, EventKind, IrError, StreamKind};
use the_store::{Outcome, Producer, Recipe, Store, StoreError};
use the_view::{Containment, Epoch, Epochs, Policy, RecordingEpochs, View, ViewError, epoch, segment, testing};

/// One recording's epoch rows and segment rows.
type Tables = (Vec<[i64; epoch::WIDTH]>, Vec<[i64; segment::WIDTH]>);

/// The synthetic datasets the epochs are tested on, by the id each is pinned under.
const DATASETS: [(&str, Fixture); 3] = [
  ("trials", testing::trials),
  ("reading", testing::reading),
  ("blocks", testing::blocks),
];

/// A store of [`DATASETS`] in a fresh directory, for a test that counts artifacts or asserts an outcome.
fn store() -> Result<Scratch, Box<dyn std::error::Error>> {
  scratch(&DATASETS)
}

/// The store of [`DATASETS`] shared by the tests that only read what views hold.
fn shared() -> Result<Arc<Scratch>, Box<dyn std::error::Error>> {
  common::shared(&DATASETS)
}

/// Feature `name` per epoch of `epochs`' first recording.
fn first(epochs: &Epochs, name: &str) -> Result<Vec<f32>, ViewError> {
  epochs
    .recording(0)
    .ok_or_else(|| ViewError::Request("no recording".into()))?
    .feature(name)
}

/// Recording 0's epochs of the reading dataset under `spec`, as (epoch rows, segment rows).
fn reading(store: &Store, spec: &Epoch) -> Result<Tables, Box<dyn std::error::Error>> {
  let epochs = View::open(store, "reading")?.epochs(spec)?;
  let recording = epochs.recording(0).ok_or("a recording")?;

  Ok((recording.epochs().to_vec(), recording.segments().to_vec()))
}

#[test]
fn every_extent_epoch_equals_its_ir_extent_bit_for_bit() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;

  for (dataset, anchor, stream) in [
    ("trials", EventKind::Trial, "eeg"),
    ("reading", EventKind::Fixation, "eeg"),
    ("reading", EventKind::Fixation, "gaze"),
    ("reading", EventKind::Sentence, "eeg"),
    ("blocks", EventKind::Trial, "eeg"),
  ] {
    let epochs = View::open(store, dataset)?.epochs(&Epoch::new(anchor, stream))?;
    let mut checked = 0;

    for recording in epochs.recordings() {
      let ir = recording.recording();
      let stream_code = i64::try_from(ir.stream_index(stream).ok_or("no stream")?)?;

      for row in recording.segments() {
        // An anchor may have several extents in a stream; the segment must be exactly one of them.
        let got = recording.samples(row)?;
        let mut matches = 0;

        for candidate in ir.extents()? {
          if candidate[extent::EVENT] == row[segment::EVENT] && candidate[extent::STREAM] == stream_code {
            let expected = ir.extent_samples(candidate)?;
            matches += usize::from(std::ptr::eq(got.as_ptr(), expected.as_ptr()) && got.len() == expected.len());
          }
        }

        assert_eq!(
          matches, 1,
          "{dataset} {stream} segment {row:?} is one extent, not a copy"
        );

        checked += 1;
      }
    }

    assert!(checked > 0, "{dataset} {stream} has epochs");
  }

  Ok(())
}

#[test]
fn anchors_without_samples_are_counted_not_epoched() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;
  let epochs = View::open(store, "trials")?.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;

  assert_eq!(epochs.recordings().len(), 3);

  for recording in epochs.recordings() {
    let report = recording.report();
    assert!(report.has_stream);

    assert_eq!(
      (report.anchors, report.anchors_with_samples, report.epochs),
      (12, 11, 11)
    );

    assert_eq!(report.refused_window, 0);
  }

  assert_eq!(epochs.len(), 33);

  Ok(())
}

#[test]
fn onset_windows_have_one_length_and_refuse_those_leaving_their_span() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;

  // -200 to +900 ms at 1 kHz: 1,100 rows from 200 before each trial's onset; the first trial starts at row 100.
  let spec = Epoch::new(EventKind::Trial, "eeg").onset(-200_000_000, 900_000_000);
  let epochs = View::open(store, "trials")?.epochs(&spec)?;

  for recording in epochs.recordings() {
    assert_eq!((recording.report().epochs, recording.report().refused_window), (10, 1));

    let channels = recording.channels();
    let span = recording.recording().span_samples(0, 0)?;

    for epoch in 0..recording.len() {
      let segment = recording.segments_of(epoch)[0];
      assert_eq!(segment[segment::ROWS], 1100);

      let start = usize::try_from(segment[segment::START])? * channels;
      assert_eq!(recording.samples(&segment)?, &span[start..start + 1100 * channels]);
    }

    assert_eq!(
      recording.segments_of(0)[0][segment::START],
      1000 + 100 - 200,
      "trial 0's window was refused"
    );
  }

  Ok(())
}

#[test]
fn onset_windows_on_segmented_data_stay_inside_each_sentence() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;

  // -100 to +300 ms at 500 Hz: rows -50..150 of each fixation's onset. Spans (one per sentence) start at rows 0, 650
  // and 1,700 of part 0; the third word's second fixation of sentence 0 (onset 510) would end at 660 > 650.
  let spec = Epoch::new(EventKind::Fixation, "eeg").onset(-100_000_000, 300_000_000);
  let epochs = View::open(store, "reading")?.epochs(&spec)?;
  let recording = epochs.recording(0).ok_or("a recording")?;

  assert_eq!((recording.report().epochs, recording.report().refused_window), (9, 1));

  assert_eq!(
    recording.segments(),
    [
      [3, 0, 0, 200, 200],
      [6, 0, 0, 400, 200],
      [10, 1, 0, 850, 200],
      [13, 1, 0, 1050, 200],
      [12, 1, 0, 1110, 200],
      [17, 1, 0, 1250, 200],
      [16, 1, 0, 1310, 200],
      [15, 1, 0, 1370, 200],
      [22, 2, 0, 1900, 200],
    ]
  );

  let channels = recording.channels();

  for row in recording.segments() {
    let (span, start) = (
      usize::try_from(row[segment::SPAN])?,
      usize::try_from(row[segment::START])?,
    );

    let span_start = [0, 650, 1700][span];
    let within = recording.recording().span_samples(0, span)?;
    let offset = (start - span_start) * channels;

    assert_eq!(recording.samples(row)?, &within[offset..offset + 200 * channels]);
  }

  Ok(())
}

#[test]
fn policies_pick_the_first_the_longest_or_every_fixation_in_ordinal_order() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;
  let fixations = Epoch::new(EventKind::Fixation, "eeg");

  // Fixation k of a word starts 60k rows into its slot and lasts 40 rows (k = 0) or 50; fixations were written last
  // ordinal first, so event rows fall as ordinals rise.
  let (epochs, segments) = reading(store, &fixations.clone().policy(Policy::First))?;

  assert_eq!(
    epochs,
    [
      [0, 2, 0, 1, 40],
      [0, 4, 1, 1, 40],
      [0, 9, 2, 1, 40],
      [0, 11, 3, 1, 40],
      [0, 14, 4, 1, 40],
      [0, 21, 5, 1, 40]
    ]
  );

  assert_eq!(
    segments,
    [
      [3, 0, 0, 250, 40],
      [6, 0, 0, 450, 40],
      [10, 1, 0, 900, 40],
      [13, 1, 0, 1100, 40],
      [17, 1, 0, 1300, 40],
      [22, 2, 0, 1950, 40]
    ],
    "ordinal 0, not the lowest event row"
  );

  let (epochs, segments) = reading(store, &fixations.clone().policy(Policy::Largest))?;

  assert_eq!(
    epochs.iter().map(|e| e[epoch::ROWS]).collect::<Vec<_>>(),
    [40, 50, 40, 50, 50, 40]
  );

  assert_eq!(
    segments,
    [
      [3, 0, 0, 250, 40],
      [5, 0, 0, 510, 50],
      [10, 1, 0, 900, 40],
      [12, 1, 0, 1160, 50],
      [16, 1, 0, 1360, 50],
      [22, 2, 0, 1950, 40]
    ],
    "on the tie between ordinals 1 and 2 (events 16 and 15), the first"
  );

  let (epochs, segments) = reading(store, &fixations.clone().policy(Policy::Concat))?;

  assert_eq!(
    epochs,
    [
      [0, 2, 0, 1, 40],
      [0, 4, 1, 2, 90],
      [0, 9, 3, 1, 40],
      [0, 11, 4, 2, 90],
      [0, 14, 6, 3, 140],
      [0, 21, 9, 1, 40]
    ]
  );

  assert_eq!(
    segments.iter().map(|s| s[segment::EVENT]).collect::<Vec<_>>(),
    [3, 6, 5, 10, 13, 12, 17, 16, 15, 22],
    "each word's fixations in ordinal order"
  );

  let (epochs, _) = reading(store, &fixations)?;
  assert_eq!(epochs.len(), 10, "every fixation");

  Ok(())
}

#[test]
fn nested_anchors_form_their_own_groups_and_an_anchor_keeps_all_its_extents() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "blocks")?;

  let trials = |policy| -> Result<Tables, Box<dyn std::error::Error>> {
    let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg").policy(policy))?;
    let recording = epochs.recording(0).ok_or("a recording")?;

    Ok((recording.epochs().to_vec(), recording.segments().to_vec()))
  };

  // Blocks are rows 0 and 4 (rows 0..400 and 400..800); trials 1-3 and 5-7, 100 rows each from 100 x trial into
  // their block; trial 7 is two extents, at 750 (written first) and 700, read in that table order.
  let (epochs, segments) = trials(Policy::Concat)?;

  assert_eq!(
    epochs,
    [
      [0, 0, 0, 1, 400],
      [0, 0, 1, 3, 300],
      [0, 4, 4, 1, 400],
      [0, 4, 5, 4, 300]
    ]
  );

  assert_eq!(
    segments
      .iter()
      .map(|s| (s[segment::EVENT], s[segment::START]))
      .collect::<Vec<_>>(),
    [
      (0, 0),
      (1, 100),
      (2, 200),
      (3, 300),
      (4, 400),
      (5, 500),
      (6, 600),
      (7, 750),
      (7, 700)
    ],
    "a block apart from its trials; an anchor's extents in table order"
  );

  let (epochs, _) = trials(Policy::All)?;
  assert_eq!(epochs.len(), 8, "one epoch per anchor, the two-extent trial included");
  assert_eq!(epochs[7], [0, 4, 7, 2, 100]);

  // An onset window is cut around an anchor's first extent in table order only: trial 7's at 750, 100 rows from 50
  // rows before it.
  let windowed = view.epochs(&Epoch::new(EventKind::Trial, "eeg").onset(-200_000_000, 200_000_000))?;

  let t7 = windowed
    .recording(0)
    .ok_or("a recording")?
    .segments()
    .iter()
    .filter(|s| s[segment::EVENT] == 7)
    .copied()
    .collect::<Vec<_>>();

  assert_eq!(t7, [[7, 0, 0, 700, 100]]);

  let (epochs, _) = trials(Policy::Largest)?;

  assert_eq!(
    epochs.iter().map(|e| e[epoch::ROWS]).collect::<Vec<_>>(),
    [400, 100, 400, 100]
  );

  Ok(())
}

#[test]
fn a_feature_is_read_at_the_event_of_its_declared_kind() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;
  let view = View::open(store, "reading")?;
  let words = view.epochs(&Epoch::new(EventKind::Fixation, "eeg").policy(Policy::First))?;

  assert_eq!(
    first(&words, "fixations")?,
    [1.0, 2.0, 1.0, 2.0, 3.0, 1.0],
    "the parent word's"
  );

  let sentences = view.epochs(&Epoch::new(EventKind::Sentence, "eeg"))?;

  assert!(
    first(&sentences, "fixations")?.iter().all(|v| v.is_nan()),
    "no word above a sentence"
  );

  assert!(matches!(first(&words, "TRT"), Err(ViewError::Request(_))));

  // A trial feature on trials nested in block trials: each anchor's own value, never its block's; a block is a group
  // of its own, apart from the trials it holds.
  let view = View::open(store, "blocks")?;
  let trials = |policy| view.epochs(&Epoch::new(EventKind::Trial, "eeg").policy(policy));
  let all = [10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0, 23.0];

  assert_eq!(
    first(&trials(Policy::All)?, "rt")?,
    all,
    "the last trial's two extents: one value"
  );

  assert_eq!(first(&trials(Policy::First)?, "rt")?, [10.0, 11.0, 20.0, 21.0]);

  let concat = first(&trials(Policy::Concat)?, "rt")?;
  assert_eq!(concat[0], 10.0);

  assert!(
    concat[1].is_nan() && concat[3].is_nan(),
    "three trials have no single value"
  );

  Ok(())
}

#[test]
fn unmet_capabilities_missing_streams_and_lost_pins_are_refused_before_any_work() -> TestResult {
  let (_root, store) = store()?;
  let before = store.keys()?.len();
  let view = View::open(&store, "trials")?;

  let unmet = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"));
  assert!(matches!(&unmet, Err(ViewError::Unmet { missing, .. }) if missing == &[Capability::NeuralFixation]));

  let no_gaze = view.epochs(&Epoch::new(EventKind::Trial, "gaze"));
  assert!(matches!(&no_gaze, Err(ViewError::NoStream { recordings, .. }) if recordings.len() == 3));
  assert!(matches!(View::open(&store, "absent"), Err(ViewError::NotBuilt(_))));

  // A pin naming an artifact the store does not hold: built once, then lost.
  let gone = Recipe::new("test.gone", Producer::built_in("test", "1")).key();
  store.pin(&DatasetId::from_static("lost").pin(), &gone)?;

  assert!(matches!(View::open(&store, "lost"), Err(ViewError::Ir(IrError::Lost { key, .. })) if key == gone));

  // A pin holding no key is an error, not "never built".
  std::fs::write(
    store.root().join("pins").join(DatasetId::from_static("garbled").pin()),
    "not a key",
  )?;

  let garbled = View::open(&store, "garbled");

  assert!(matches!(
    garbled,
    Err(ViewError::Ir(IrError::Store(StoreError::InvalidKey(_))))
  ));

  assert_eq!(store.keys()?.len(), before, "nothing was published");

  Ok(())
}

#[test]
fn one_artifact_serves_every_task_and_a_rerun_is_a_hit() -> TestResult {
  let (_root, store) = store()?;
  let spec = Epoch::new(EventKind::Trial, "eeg");
  let all = View::open(&store, "trials")?.epochs(&spec)?;

  assert_eq!(all.outcome(), Outcome::Created);

  let published = store.keys()?.len();

  let overt = View::open(&store, "trials")?.tasks(&["overt"])?.epochs(&spec)?;

  assert_eq!(
    (overt.outcome(), overt.key()),
    (Outcome::Hit, all.key()),
    "the same artifact"
  );

  assert_eq!(store.keys()?.len(), published);

  let [recording]: [RecordingEpochs<'_>; 1] = overt.recordings().try_into().map_err(|_| "one recording")?;
  assert_eq!(recording.recording().meta().id.subject, "P03");
  assert_eq!(Some(recording.epochs()), all.recording(2).map(|third| third.epochs()));

  assert_eq!(
    (overt.len(), overt.locate(10), overt.locate(11)),
    (11, Some((0, 10)), None)
  );

  assert_eq!(
    (all.locate(0), all.locate(21), all.locate(22)),
    (Some((0, 0)), Some((1, 10)), Some((2, 0)))
  );

  assert!(matches!(
    View::open(&store, "trials")?.tasks(&["listen"]),
    Err(ViewError::Request(_))
  ));

  Ok(())
}

#[test]
fn a_narrowed_view_numbers_its_epochs_apart_from_the_rows_of_the_table() -> TestResult {
  let fixtures = shared()?;
  let store = &fixtures.1;
  let spec = Epoch::new(EventKind::Trial, "eeg");

  // Three recordings of 11 epochs and one segment each; `overt` is the third's task.
  let all = View::open(store, "trials")?.epochs(&spec)?;
  let overt = View::open(store, "trials")?.tasks(&["overt"])?.epochs(&spec)?;

  let third = all.recording(2).ok_or("three recordings")?;
  let only = overt.recording(0).ok_or("one recording")?;

  assert!(overt.recording(1).is_none() && all.recording(3).is_none());

  assert_eq!(
    (only.position(), third.position()),
    (2, 2),
    "the position in the index, not among the selected"
  );

  assert_eq!((only.row(0), only.row(10)), (22, 32), "rows of the dataset's table");
  assert_eq!((only.segment_rows(0), only.segment_rows(10)), (22..23, 32..33));
  assert_eq!(only.segments_of(3), third.segments_of(3));

  // The view's own numbering starts at 0 whatever is selected; `row` converts it.
  assert_eq!((overt.row(0), overt.row(10), overt.row(11)), (Some(22), Some(32), None));
  assert_eq!((all.row(0), all.row(22), all.row(33)), (Some(0), Some(22), None));

  let (recording, epoch) = overt.epoch(4).ok_or("in range")?;
  assert_eq!((recording.position(), epoch, recording.row(epoch)), (2, 4, 26));
  assert!(overt.epoch(11).is_none());

  let (recording, epoch) = all.epoch(15).ok_or("in range")?;
  assert_eq!((recording.position(), epoch, recording.row(epoch)), (1, 4, 15));

  // Every epoch's table row names its recording, and the view's rows are the table's own rows.
  for index in 0..overt.len() {
    let (recording, epoch) = overt.epoch(index).ok_or("in range")?;
    assert_eq!(recording.epochs()[epoch][epoch::RECORDING], 2);
    assert_eq!(overt.row(index), Some(recording.row(epoch)));
  }

  // And back: a row of the table is an epoch of the view only where its recording is selected.
  let (recording, epoch) = overt.at_row(26).ok_or("a row of the third recording")?;
  assert_eq!((recording.position(), epoch, overt.index_of(26)), (2, 4, Some(4)));

  for row in [0, 10, 11, 21, 33, usize::MAX] {
    assert!(
      overt.at_row(row).is_none() && overt.index_of(row).is_none(),
      "row {row} is not the third recording's"
    );
  }

  for views in [&all, &overt] {
    for index in 0..views.len() {
      let row = views.row(index).ok_or("in range")?;
      let (recording, epoch) = views.at_row(row).ok_or("a selected row")?;

      assert_eq!(views.index_of(row), Some(index));
      assert_eq!(recording.row(epoch), row);
    }
  }

  let (recording, epoch) = all.at_row(21).ok_or("the second recording's last row")?;
  assert_eq!((recording.position(), epoch), (1, 10));
  assert!(all.at_row(33).is_none(), "past the table");

  Ok(())
}

#[test]
fn a_flag_is_read_by_epoch_and_segment_in_any_recording() -> TestResult {
  let fixtures = shared()?;
  let view = View::open(&fixtures.1, "reading")?;
  let kept = view.epochs(&Epoch::new(EventKind::Fixation, "eeg").containment(Containment::Keep))?;

  // Both recordings read the same sentences: in each, event 23's two segments (its head in the previous sentence's
  // buffer, its tail in a span of its own) are the only flagged ones. The second recording's rows do not start at 0.
  for selected in 0..2 {
    let recording = kept.recording(selected).ok_or("two recordings")?;
    let mut flagged = Vec::new();

    for epoch in 0..recording.len() {
      for (index, row) in recording.segments_of(epoch).iter().enumerate() {
        if recording.is_outside(epoch, index) {
          flagged.push((row[segment::EVENT], row[segment::SPAN], row[segment::ROWS]));
        }
      }

      assert!(
        !recording.is_outside(epoch, recording.segments_of(epoch).len()),
        "past the epoch's segments"
      );
    }

    assert_eq!(flagged, [(23, 1, 40), (23, 3, 30)], "recording {selected}");
    assert!(!recording.is_outside(recording.len(), 0), "past the recording's epochs");
  }

  // Excluded, nothing is flagged anywhere.
  let excluded = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;

  for recording in excluded.recordings() {
    assert!((0..recording.len()).all(|epoch| !recording.is_outside(epoch, 0)));
  }

  Ok(())
}

#[test]
fn asking_a_view_again_returns_the_tables_it_already_opened() -> TestResult {
  let (_root, store) = store()?;
  let view = View::open(&store, "reading")?;
  let spec = Epoch::new(EventKind::Fixation, "eeg");

  let first = view.epochs(&spec)?;
  let again = view.epochs(&spec)?;
  let rows = |epochs: &Epochs| epochs.recording(1).map(|recording| recording.epochs().as_ptr());

  assert_eq!((first.outcome(), again.outcome()), (Outcome::Created, Outcome::Hit));

  assert_eq!(
    rows(&first),
    rows(&again),
    "the same mapped table, not one mapped and checked again"
  );

  // Another spec is another artifact; another `View` opens its own.
  let other = view.epochs(&spec.clone().policy(Policy::First))?;
  assert_ne!(rows(&first), rows(&other));

  let apart = View::open(&store, "reading")?.epochs(&spec)?;
  assert_ne!(rows(&first), rows(&apart));

  assert_eq!(
    apart.recording(1).map(|r| r.epochs().to_vec()),
    first.recording(1).map(|r| r.epochs().to_vec())
  );

  Ok(())
}

#[test]
fn epochs_are_the_same_bytes_on_one_thread_as_on_every_core() -> TestResult {
  let specs = [
    ("reading", Epoch::new(EventKind::Fixation, "eeg")),
    ("reading", Epoch::new(EventKind::Fixation, "eeg").policy(Policy::Concat)),
    (
      "reading",
      Epoch::new(EventKind::Fixation, "eeg").policy(Policy::Largest),
    ),
    (
      "reading",
      Epoch::new(EventKind::Fixation, "eeg").containment(Containment::Keep),
    ),
    (
      "reading",
      Epoch::new(EventKind::Fixation, "eeg").onset(-100_000_000, 300_000_000),
    ),
    ("blocks", Epoch::new(EventKind::Trial, "eeg").policy(Policy::First)),
    ("trials", Epoch::new(EventKind::Trial, "eeg")),
  ];

  // Every view artifact's content hash after each spec is built in a fresh store on a pool of `threads`.
  let build = |threads: usize| -> Result<_, Box<dyn std::error::Error>> {
    let (_root, store) = store()?;

    on_threads(threads, || -> Result<(), ViewError> {
      for (dataset, spec) in &specs {
        let epochs = View::open(&store, dataset)?.epochs(spec)?;

        assert_eq!(epochs.outcome(), Outcome::Created);
      }

      Ok(())
    })??;

    view_outputs(&store)
  };

  let alone = build(1)?;

  assert_eq!(alone.len(), specs.len(), "an artifact per spec");
  assert_eq!(alone, build(8)?);

  Ok(())
}

#[test]
fn a_stream_is_found_by_its_kind_or_refused_with_the_names() -> TestResult {
  let fixtures = shared()?;
  let reading = View::open(&fixtures.1, "reading")?;

  assert_eq!(reading.stream(StreamKind::Neural)?, "eeg");
  assert_eq!(reading.stream(StreamKind::Gaze)?, "gaze");

  let trials = View::open(&fixtures.1, "trials")?;
  let none = trials.stream(StreamKind::Gaze);

  assert!(
    matches!(&none, Err(ViewError::Request(reason)) if reason.contains("no gaze stream")),
    "{none:?}"
  );

  Ok(())
}

#[test]
fn a_word_onset_is_an_epoch_of_its_own_carrying_its_word_its_index_and_its_sentence() -> TestResult {
  let (_root, store) = scratch(&[("listening", testing::listening)])?;
  let view = View::open(&store, "listening")?;

  // 3 + 5 + 2 words per listener: every word onset is its own group, so even `first` keeps them all.
  let spec = Epoch::new(EventKind::WordOnset, "eeg")
    .onset(0, 40_000_000)
    .policy(Policy::First);
  let words = view.epochs(&spec)?;

  assert_eq!(words.len(), 4 * 10);

  let recording = words.recording(0).ok_or("a recording")?;
  let groups: Vec<i64> = recording.epochs().iter().map(|row| row[epoch::GROUP]).collect();
  let anchors: Vec<i64> = (0..recording.len())
    .map(|e| recording.segments_of(e)[0][segment::EVENT])
    .collect();

  assert_eq!(groups, anchors, "an onset's group is the onset itself");

  // A frame reads each epoch's word, its place in the sentence and, inside a fold, the sentence it belongs to.
  let masks = view.masks(&words, EventKind::Sentence)?;
  let splits = view.splits(&the_view::Split::new(the_view::Protocol::Loso, EventKind::Sentence))?;
  let frame = view
    .frame(&words, &the_view::Signal::default())?
    .fold(&masks, &splits, 0)?;
  let dataset = view.dataset();
  let text = |id: u64| {
    dataset
      .texts()
      .get(the_ir::ContentId(id))
      .map(|(_, text)| text.to_owned())
  };

  assert_eq!(
    frame.channels().len(),
    4,
    "the EOG channel is not neural, so a frame leaves it out"
  );

  for (position, sentence) in testing::SENTENCES.iter().enumerate() {
    let before: usize = testing::SENTENCES[..position]
      .iter()
      .map(|s| s.split(' ').count())
      .sum();
    let row = u32::try_from(words.row(before).ok_or("an epoch")?)?;

    assert_eq!(frame.word_index(row), Some(0), "{sentence}");
    assert_eq!(frame.word(row).and_then(text).as_deref(), sentence.split(' ').next());
    assert_eq!(
      frame.text(row).and_then(text).as_deref(),
      Some(*sentence),
      "an onset's text is the sentence heard"
    );
    assert_eq!(frame.unit_text(row).and_then(text).as_deref(), Some(*sentence));
  }

  let last = u32::try_from(words.row(9).ok_or("an epoch")?)?;

  assert_eq!(
    (frame.word_index(last), frame.word(last).and_then(text).as_deref()),
    (Some(1), Some("sing"))
  );

  // Fixation anchors keep their key: only word anchors moved to a version of their own.
  assert_eq!(the_view::WORD_EPOCHS_VERSION, the_view::EPOCHS_VERSION + 1);

  Ok(())
}
