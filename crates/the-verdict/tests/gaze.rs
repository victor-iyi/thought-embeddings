//! Gaze features from a frame's fixations, and the gaze floor: listed where it applies and refused where it cannot be
//! fitted.

mod common;

use std::error::Error;
use std::fs::OpenOptions;
use std::io::{Seek, SeekFrom, Write};

use common::close;
use common::fold::{Fold, TestResult, fold};
use common::text::text_case;
use the_ir::EventKind;
use the_store::{Cancel, Store};
use the_verdict::{
  DEFAULT_RIDGE, Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, GazeFeatures, NamedFeatures, Readings, TextTargets,
  VerdictError, floor_ranking, gaze_features, gaze_features_from,
};
use the_view::testing::CohortSize;
use the_view::{Frame, ReadRole, testing};

/// A frame's unit readings, their unit rows and their gaze features.
type Gazed = (Readings, Vec<u32>, Option<GazeFeatures>);

/// The gaze features of `fold`, a dataset's fixation epochs split by sentence.
fn gaze_of(fold: &Fold) -> Result<Gazed, Box<dyn Error>> {
  let units = Readings::from_units(&fold.view, &fold.frame, &Cancel::new())?;
  let gaze = gaze_features(&fold.view, &fold.frame, &units, &Cancel::new())?;

  Ok((units.readings, units.units, gaze))
}

#[test]
fn gaze_features_hold_presence_count_and_durations() -> TestResult {
  let reading = fold("reading", EventKind::Fixation, EventKind::Sentence, |store, name| {
    Ok(testing::reading_cohort(store, name)?)
  })?;
  let (readings, _, gaze) = gaze_of(&reading)?;
  let gaze = gaze.ok_or("fixations carry gaze")?;

  assert_eq!(
    gaze.values.dim(),
    the_verdict::GAZE_SUMMARIES + 2 * the_verdict::GAZE_SLOTS
  );
  assert_eq!(gaze.values.len(), readings.len());
  assert_eq!(gaze.folded, 0, "no sentence reaches the last slot");

  // "the cat sat" at 500 Hz: word 1 fixated once (40 rows), word 2 twice (40 and 50 rows), word 0 never. Durations
  // are row counts over the rate; the sums and the deviation round within a few units of 1e-16.
  let rows: Vec<usize> = (0..readings.len())
    .filter(|&row| readings.length(row) == Some(3))
    .collect();
  assert!(!rows.is_empty(), "every reader reads the first sentence");

  for row in rows {
    let values = gaze.values.row(row);
    let durations = [0.08, 0.08, 0.1];
    let mean = 0.26 / 3.0;
    let deviation = (durations.iter().map(|d: &f64| (d - mean).powi(2)).sum::<f64>() / 3.0).sqrt();

    assert_eq!(&values[..3], &[3.0, 3.0, 1.0], "members, words, members over words");

    for (at, want) in [(3, 0.26), (4, mean), (5, deviation), (6, 0.08), (7, 0.1)] {
      close(values[at], want, 1e-12, "a duration summary");
    }

    let (presence, slots) = values[the_verdict::GAZE_SUMMARIES..].split_at(the_verdict::GAZE_SLOTS);

    assert_eq!(&presence[..4], &[0.0, 1.0, 1.0, 0.0]);
    assert!(presence[4..].iter().all(|&flag| flag == 0.0));
    close(slots[1], 0.08, 1e-12, "word 1");
    close(slots[2], 0.18, 1e-12, "word 2");
    assert!(slots[3..].iter().all(|&duration| duration == 0.0));
  }

  Ok(())
}

#[test]
fn words_past_the_last_slot_fold_into_it_and_are_counted() -> TestResult {
  const SIZE: CohortSize = CohortSize {
    subjects: 4,
    sentences: 2,
    words: 70,
    channels: 1,
  };

  let long = fold("long", EventKind::Fixation, EventKind::Sentence, |store, name| {
    Ok(testing::cohort(store, name, SIZE)?)
  })?;
  let (readings, _, gaze) = gaze_of(&long)?;
  let gaze = gaze.ok_or("fixations carry gaze")?;
  let last = the_verdict::GAZE_SLOTS - 1;

  // Words 64 to 69 are fixated 0, 1, 2, 3, 0 and 1 times; slot 63 also holds word 63's own three fixations.
  let per_unit: usize = (last + 1..SIZE.words).map(CohortSize::fixations_on).sum();
  let rows: usize = (last..SIZE.words)
    .flat_map(|word| (0..CohortSize::fixations_on(word)).map(move |at| CohortSize::fixation(word, at).1))
    .sum();

  assert_eq!(gaze.folded, (per_unit * readings.len()) as u64);

  for row in 0..readings.len() {
    let values = gaze.values.row(row);

    assert_eq!(
      values[the_verdict::GAZE_SUMMARIES + last],
      1.0,
      "the last slot is present"
    );
    close(
      values[the_verdict::GAZE_SUMMARIES + 2 * last + 1],
      f64::from(u32::try_from(rows)?) / CohortSize::RATE_HZ,
      1e-12,
      "the last slot's durations",
    );
  }

  Ok(())
}

/// The cohort `SMALL` read through fixation epochs of `policy`, cut by `window` (onset, in ns) when given, on the
/// task `task` alone when given: its sentence readings' gaze features.
fn cohort_gaze(
  policy: the_view::Policy,
  window: Option<(i64, i64)>,
  task: Option<&str>,
) -> Result<GazeFeatures, Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::cohort(&store, "cohort", SMALL)?;

  let view = the_view::View::open(&store, "cohort")?;
  let view = match task {
    Some(task) => view.tasks(&[task])?,
    None => view,
  };
  let spec = the_view::Epoch::new(EventKind::Fixation, "eeg").policy(policy);
  let spec = match window {
    Some((start, end)) => spec.onset(start, end),
    None => spec,
  };
  let epochs = view.epochs(&spec)?;
  let masks = view.masks(&epochs, EventKind::Sentence)?;
  let splits = view.splits(&the_view::Split::new(the_view::Protocol::Loso, EventKind::Sentence))?;
  let frame = view
    .frame(&epochs, &the_view::Signal::default())?
    .fold(&masks, &splits, 0)?;
  let units = Readings::from_units(&view, &frame, &Cancel::new())?;

  Ok(gaze_features(&view, &frame, &units, &Cancel::new())?.ok_or("fixations carry gaze")?)
}

/// A cohort whose words 1, 2, 3, 5, 6 and 7 are fixated 1, 2, 3, 1, 2 and 3 times (the first fixation 8 rows at
/// 500 Hz, each later one 10).
const SMALL: CohortSize = CohortSize {
  subjects: 4,
  sentences: 2,
  words: 8,
  channels: 1,
};

/// `n` as an f64.
fn float(n: usize) -> f64 {
  f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// Word `word`'s total reading time in seconds: every fixation on it.
fn total_seconds(word: usize) -> f64 {
  let rows: usize = (0..CohortSize::fixations_on(word))
    .map(|at| CohortSize::fixation(word, at).1)
    .sum();

  float(rows) / CohortSize::RATE_HZ
}

/// Asserts every row of `gaze` reads each fixated word of `SMALL` once, with `duration(word)` as its epoch's fixation
/// duration, every fixation on the word counted and its total reading time in its slot.
fn assert_word_reading(gaze: &GazeFeatures, duration: fn(usize) -> f64) {
  let fixated: Vec<usize> = (0..SMALL.words)
    .filter(|&word| CohortSize::fixations_on(word) > 0)
    .collect();
  let members = float(fixated.len());
  let mean = |value: fn(usize) -> f64| fixated.iter().map(|&word| value(word)).sum::<f64>() / members;
  let summaries = the_verdict::GAZE_SUMMARIES;

  assert!(!gaze.values.is_empty(), "some sentence readings");

  for row in 0..gaze.values.len() {
    let values = gaze.values.row(row);

    assert_eq!(values[0], members, "one epoch per fixated word");
    close(
      values[4],
      mean(duration),
      1e-12,
      "the mean duration is the fixations', not the window's",
    );
    close(
      values[8],
      8.0 / CohortSize::RATE_HZ,
      1e-12,
      "the words' first fixations",
    );
    close(
      values[9],
      mean(|word| float(CohortSize::fixations_on(word))),
      1e-12,
      "every fixation on a word",
    );
    close(values[10], mean(total_seconds), 1e-12, "the words' total reading times");

    for &word in &fixated {
      close(
        values[summaries + the_verdict::GAZE_SLOTS + word],
        total_seconds(word),
        1e-12,
        "a slot holds its word's total reading time",
      );
    }
  }
}

#[test]
fn under_a_fixed_window_durations_are_the_fixations_own_and_a_word_counts_every_fixation_on_it() -> TestResult {
  // The first fixation of each word, 60 ms from its onset: every epoch is 30 rows long whatever its fixation lasts.
  let gaze = cohort_gaze(the_view::Policy::First, Some((0, 60_000_000)), None)?;

  assert_word_reading(&gaze, |_| 8.0 / CohortSize::RATE_HZ);

  Ok(())
}

#[test]
fn a_view_narrowed_to_a_later_task_reads_its_own_fixations_and_no_zeros() -> TestResult {
  // Each subject's `read` recording follows its `listen` one in the index, so its epoch rows lie past the selected
  // recordings' count.
  let gaze = cohort_gaze(the_view::Policy::First, Some((0, 60_000_000)), Some("read"))?;

  assert_word_reading(&gaze, |_| 8.0 / CohortSize::RATE_HZ);

  Ok(())
}

#[test]
fn a_concatenated_epoch_lasts_as_long_as_all_its_fixations() -> TestResult {
  let gaze = cohort_gaze(the_view::Policy::Concat, None, None)?;

  assert_word_reading(&gaze, total_seconds);

  Ok(())
}

/// Overwrites the data of every sample part of every recording `frame` reads with all-ones bytes (a NaN in f32),
/// keeping each file's header and length.
fn poison_samples(store: &Store, frame: &Frame) -> TestResult {
  for read in frame.reads().iter().filter(|read| read.role == ReadRole::Samples) {
    let artifact = store.get(&read.key)?.ok_or("the recording is stored")?;

    for stream in std::fs::read_dir(artifact.dir.join("streams"))? {
      for file in std::fs::read_dir(stream?.path())? {
        let path = file?.path();
        let named = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();

        if !named.starts_with("part-") {
          continue;
        }

        let bytes = std::fs::read(&path)?;
        let header = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        let mut file = OpenOptions::new().write(true).open(&path)?;

        assert_eq!(bytes[6], 1, "a version 1 header");
        file.seek(SeekFrom::Start(header as u64))?;
        file.write_all(&vec![0xff; bytes.len() - header])?;
      }
    }
  }

  Ok(())
}

#[test]
fn gaze_features_read_no_sample() -> TestResult {
  let Fold {
    root: _root,
    store,
    view,
    frame,
    ..
  } = fold("reading", EventKind::Fixation, EventKind::Sentence, |store, name| {
    Ok(testing::reading_cohort(store, name)?)
  })?;
  let units = Readings::from_units(&view, &frame, &Cancel::new())?;
  let before = gaze_features(&view, &frame, &units, &Cancel::new())?;

  // The store notices a rewritten file when it next opens the recording, so the same frame is asked again: any
  // sample it reads now is NaN.
  poison_samples(&store, &frame)?;

  let again = Readings::from_units(&view, &frame, &Cancel::new())?;
  let after = gaze_features(&view, &frame, &again, &Cancel::new())?;

  assert_eq!(again, units);
  assert!(before.is_some());
  assert_eq!(after, before, "the same features from poisoned samples");

  let recording = frame.epochs().recording(0).ok_or("a recording")?;
  let samples = recording.samples(&recording.segments_of(0)[0])?;

  assert!(
    !samples.is_empty() && samples.iter().all(|value| value.is_nan()),
    "a sample read now sees the poison"
  );

  Ok(())
}

#[test]
fn gaze_features_from_members_in_hand_are_bit_for_bit_the_ones_computed_from_the_frame() -> TestResult {
  let Fold {
    root: _root,
    store: _store,
    view,
    frame,
    ..
  } = fold("reading", EventKind::Fixation, EventKind::Sentence, |store, name| {
    Ok(testing::reading_cohort(store, name)?)
  })?;
  let units = Readings::from_units(&view, &frame, &Cancel::new())?;
  let members = frame.unit_members()?;

  let computed = gaze_features(&view, &frame, &units, &Cancel::new())?.ok_or("fixations carry gaze")?;
  let handed = gaze_features_from(&view, &frame, &units, &members, &Cancel::new())?.ok_or("and with members")?;
  let bits = |gaze: &GazeFeatures| {
    gaze
      .values
      .as_slice()
      .iter()
      .map(|value| value.to_bits())
      .collect::<Vec<_>>()
  };

  assert_eq!(bits(&handed), bits(&computed));
  assert_eq!(
    (handed.values.dim(), handed.folded),
    (computed.values.dim(), computed.folded)
  );

  // Trials have no gaze route with members in hand either.
  let Fold {
    root: _trial_root,
    store: _trial_store,
    view,
    frame,
    ..
  } = fold("trials", EventKind::Trial, EventKind::Trial, |store, name| {
    Ok(testing::trial_cohort(store, name)?)
  })?;
  let units = Readings::from_units(&view, &frame, &Cancel::new())?;

  assert_eq!(
    gaze_features_from(&view, &frame, &units, &frame.unit_members()?, &Cancel::new())?,
    None
  );

  Ok(())
}

#[test]
fn a_trial_has_no_gaze_route() -> TestResult {
  let Fold {
    root: _root,
    store: _store,
    view,
    frame,
    ..
  } = fold("trials", EventKind::Trial, EventKind::Trial, |store, name| {
    Ok(testing::trial_cohort(store, name)?)
  })?;
  let units = Readings::from_units(&view, &frame, &Cancel::new())?;

  assert_eq!(gaze_features(&view, &frame, &units, &Cancel::new())?, None);

  Ok(())
}

#[test]
fn with_gaze_features_passed_the_gaze_floor_is_listed_on_reader_and_on_text_galleries() -> TestResult {
  let reading = fold("reading", EventKind::Fixation, EventKind::Sentence, |store, name| {
    Ok(testing::reading_cohort(store, name)?)
  })?;
  let (_, _, gaze) = gaze_of(&reading)?;
  let gaze = gaze.ok_or("fixations carry gaze")?;
  // The listing reads only whether text targets are given, so any will do here.
  let case = text_case(0.05)?;
  let inputs = FloorInputs {
    pieces: None,
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &gaze.values,
      targets: Some(TextTargets {
        readings: &case.readings,
        texts: &case.texts,
      }),
    }],
  };
  let features = FloorSpec::Features { name: "gaze".into() };
  let to_text = FloorSpec::FeaturesToText {
    name: "gaze".into(),
    ridge: DEFAULT_RIDGE,
  };

  for gallery in [GallerySpec::CrossReader, GallerySpec::CrossReaderLengthBand { tol: 1 }] {
    let floors = FloorSpec::defaults_for(gallery, &inputs);

    assert!(floors.contains(&features) && !floors.contains(&to_text), "{gallery}");
  }

  for gallery in [GallerySpec::Text, GallerySpec::TextLengthBand { tol: 1 }] {
    let floors = FloorSpec::defaults_for(gallery, &inputs);

    assert!(floors.contains(&to_text) && !floors.contains(&features), "{gallery}");
  }

  Ok(())
}

#[test]
fn the_gaze_floor_is_refused_without_a_train_split_fit() -> TestResult {
  let case = text_case(0.05)?;
  let readings = &case.readings;
  let targets = TextTargets {
    readings,
    texts: &case.texts,
  };
  let with = |given: bool| FloorInputs {
    pieces: None,
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &case.features,
      targets: given.then_some(targets),
    }],
  };
  let spec = FloorSpec::FeaturesToText {
    name: "gaze".into(),
    ridge: DEFAULT_RIDGE,
  };
  let lengths = Gallery::text_lengths(readings, &case.texts.ids);
  let texts = Gallery::text(
    GallerySpec::Text,
    readings,
    &readings.rows_of(0),
    &case.texts.ids,
    &lengths,
  )?;
  let train: Vec<usize> = readings.rows_of(1).into_iter().chain(readings.rows_of(2)).collect();
  let cancel = Cancel::new();
  let refused = |result: Result<_, VerdictError>| matches!(result, Err(VerdictError::Floor { .. }));

  assert!(refused(floor_ranking(&spec, &texts, &with(true), &Fit::None, &cancel)));
  assert!(refused(floor_ranking(
    &spec,
    &texts,
    &with(true),
    &Fit::Enrollment { rows: train.clone() },
    &cancel
  )));
  assert!(refused(floor_ranking(
    &spec,
    &texts,
    &with(false),
    &Fit::TrainSplit { rows: train.clone() },
    &cancel
  )));

  // Fewer train readings than features cannot fit a map.
  assert!(refused(floor_ranking(
    &spec,
    &texts,
    &with(true),
    &Fit::TrainSplit {
      rows: train[..3].to_vec()
    },
    &cancel
  )));

  // On a reader gallery the per-reading floor runs and the map does not; it is refused with the same reasons.
  let readers = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let fit = Fit::TrainSplit { rows: train.clone() };

  assert!(refused(floor_ranking(&spec, &readers, &with(true), &fit, &cancel)));
  assert!(refused(floor_ranking(
    &FloorSpec::Features { name: "gaze".into() },
    &readers,
    &with(false),
    &Fit::None,
    &cancel
  )));

  // A train split holding a query is refused before anything is fitted.
  let leak = Fit::TrainSplit {
    rows: readings.rows_of(0),
  };
  assert!(matches!(
    floor_ranking(&spec, &texts, &with(true), &leak, &cancel),
    Err(VerdictError::FitSawQueries(_))
  ));

  Ok(())
}
