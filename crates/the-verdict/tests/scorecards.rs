//! Scorecards in the store: a sweep that stops resumes fold by fold, every input of a scoring is in its key, and floors
//! are shared by everything that ranks the same gallery.

mod common;

use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::{Cohort, reading_cohort};
use the_store::{Cancel, Outcome, Store};
use the_verdict::{
  Bootstrap, CachedScorecard, Cosine, Embeddings, Fit, FloorCache, FloorInputs, FloorSpec, Gallery, GallerySpec,
  ModelFit, NamedFeatures, Normalised, ReadingColumns, Readings, ScorecardRequest, ScoringContext, VerdictError,
  cached_scorecard, column_readings,
};

/// What each test returns: its first error fails it.
type TestResult = Result<(), Box<dyn Error>>;

/// A store, a cohort of five subjects and its archive normalised once.
struct Setup {
  /// The scratch directory holding the store.
  _root: tempfile::TempDir,
  /// The store.
  store: Store,
  /// The cohort.
  cohort: Cohort,
  /// Its vectors, normalised once.
  vectors: Normalised,
  /// The key of its readings.
  key: the_store::Key,
}

/// A store with the cohort's readings in it.
fn setup() -> Result<Setup, Box<dyn Error>> {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path())?;
  let cohort = reading_cohort(5, 12, 0.4)?;
  let (key, _) = column_readings(&store, &cohort.readings)?;
  let vectors = Normalised::new(cohort.embeddings.clone());

  Ok(Setup {
    _root: root,
    store,
    cohort,
    vectors,
    key,
  })
}

/// The scorecard of subject `subject`'s readings on a band gallery, found or made, counting the sources built.
fn card(
  setup: &Setup,
  subject: u32,
  context: &ScoringContext,
  floors: &[FloorSpec],
  built: &AtomicUsize,
  cancel: &Cancel,
) -> Result<CachedScorecard, VerdictError> {
  let readings = &setup.cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReaderLengthBand { tol: 1 },
    readings,
    &readings.rows_of(subject),
    &readings.all_rows(),
  )?;
  let inputs = FloorInputs::default();
  let request = ScorecardRequest {
    readings_key: setup.key,
    gallery: &gallery,
    readings,
    query_vectors: setup.vectors.digest(),
    universe_vectors: setup.vectors.digest(),
    floors,
    inputs: &inputs,
    context,
  };

  cached_scorecard(
    &setup.store,
    &request,
    || {
      built.fetch_add(1, Ordering::SeqCst);

      Cosine::from_normalised(&gallery, &setup.vectors, &setup.vectors)
    },
    cancel,
  )
}

#[test]
fn a_scorecard_is_made_once_and_found_without_building_its_source() -> TestResult {
  let setup = setup()?;
  let built = AtomicUsize::new(0);
  let floors = [FloorSpec::Length { tol: 0 }];
  let context = ScoringContext::default();

  let first = card(&setup, 0, &context, &floors, &built, &Cancel::new())?;
  let again = card(&setup, 0, &context, &floors, &built, &Cancel::new())?;

  assert_eq!((first.outcome, again.outcome), (Outcome::Created, Outcome::Hit));
  assert_eq!(first.card, again.card);
  assert_eq!((first.floors_made, first.floors_found), (1, 0));
  assert_eq!(built.load(Ordering::SeqCst), 1, "a found scorecard builds no cosine");

  Ok(())
}

#[test]
fn every_input_of_a_scoring_is_in_its_key() -> TestResult {
  let mut setup = setup()?;
  let built = AtomicUsize::new(0);
  let floors = [FloorSpec::Length { tol: 0 }];
  let context = ScoringContext::default();
  let made = |setup: &Setup, context: &ScoringContext, floors: &[FloorSpec]| -> Result<Outcome, VerdictError> {
    Ok(card(setup, 0, context, floors, &built, &Cancel::new())?.outcome)
  };

  assert_eq!(made(&setup, &context, &floors)?, Outcome::Created);
  assert_eq!(made(&setup, &context, &floors)?, Outcome::Hit);

  let other_seed = ScoringContext {
    bootstrap: Bootstrap {
      seed: 1,
      ..Bootstrap::default()
    },
    ..context.clone()
  };
  let fewer = ScoringContext {
    bootstrap: Bootstrap {
      resamples: 100,
      ..Bootstrap::default()
    },
    ..context.clone()
  };
  let named = ScoringContext {
    dataset: "elsewhere".into(),
    ..context.clone()
  };
  let declared = ScoringContext {
    model: ModelFit::declared(["Z04"]),
    ..context.clone()
  };

  for (what, changed) in [
    ("seed", &other_seed),
    ("resamples", &fewer),
    ("dataset", &named),
    ("model fit", &declared),
  ] {
    assert_eq!(made(&setup, changed, &floors)?, Outcome::Created, "{what}");
    assert_eq!(made(&setup, changed, &floors)?, Outcome::Hit, "{what}, again");
  }

  assert_eq!(
    made(
      &setup,
      &context,
      &[FloorSpec::Length { tol: 0 }, FloorSpec::Length { tol: 1 }]
    )?,
    Outcome::Created,
    "another set of floors"
  );

  // The same readings with other vectors are another scoring.
  let moved: Vec<f64> = setup
    .cohort
    .embeddings
    .as_slice()
    .iter()
    .map(|value| value + 0.25)
    .collect();
  setup.vectors = Normalised::new(Embeddings::new(moved, setup.cohort.embeddings.dim())?);

  assert_eq!(made(&setup, &context, &floors)?, Outcome::Created, "the vectors");

  Ok(())
}

#[test]
fn a_sweep_that_stops_resumes_fold_by_fold() -> TestResult {
  let setup = setup()?;
  let floors = [FloorSpec::Length { tol: 0 }];
  let context = ScoringContext::default();
  let built = AtomicUsize::new(0);

  // Folds 0 and 1 finish; fold 2 is interrupted while it ranks.
  for subject in 0..2 {
    card(&setup, subject, &context, &floors, &built, &Cancel::new())?;
  }

  let cancel = Cancel::new();
  let readings = &setup.cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReaderLengthBand { tol: 1 },
    readings,
    &readings.rows_of(2),
    &readings.all_rows(),
  )?;
  let inputs = FloorInputs::default();
  let request = ScorecardRequest {
    readings_key: setup.key,
    gallery: &gallery,
    readings,
    query_vectors: setup.vectors.digest(),
    universe_vectors: setup.vectors.digest(),
    floors: &floors,
    inputs: &inputs,
    context: &context,
  };
  let interrupted = cached_scorecard(
    &setup.store,
    &request,
    || {
      cancel.cancel();

      Cosine::from_normalised(&gallery, &setup.vectors, &setup.vectors)
    },
    &cancel,
  );

  assert!(matches!(interrupted, Err(VerdictError::Cancelled)));

  // The rerun finds the two finished folds and makes the other three.
  let outcomes: Vec<Outcome> = (0..5)
    .map(|subject| Ok(card(&setup, subject, &context, &floors, &built, &Cancel::new())?.outcome))
    .collect::<Result<_, VerdictError>>()?;

  assert_eq!(
    outcomes,
    [
      Outcome::Hit,
      Outcome::Hit,
      Outcome::Created,
      Outcome::Created,
      Outcome::Created
    ]
  );

  Ok(())
}

#[test]
fn a_floor_is_shared_by_every_fit_that_does_not_change_it() -> TestResult {
  let setup = setup()?;
  let readings = &setup.cohort.readings;
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let cache = FloorCache::new(&setup.store);
  let inputs = FloorInputs::default();
  let train: Vec<usize> = (0..readings.len()).filter(|&row| readings.subject(row) != 0).collect();
  let mut fewer = train.clone();
  fewer.pop();

  // A length floor reads no fit, whichever fit the scoring made.
  let length = FloorSpec::Length { tol: 0 };
  let none = cache.ranking(&length, &gallery, &inputs, &Fit::None, &Cancel::new())?;
  let split = cache.ranking(
    &length,
    &gallery,
    &inputs,
    &Fit::TrainSplit { rows: train.clone() },
    &Cancel::new(),
  )?;

  assert_eq!((none.outcome, split.outcome), (Outcome::Created, Outcome::Hit));
  assert_eq!(none.ranking, split.ranking);

  // A features floor is standardised on the fit, so each fit is its own floor.
  let features = Embeddings::new(
    setup.cohort.embeddings.as_slice().to_vec(),
    setup.cohort.embeddings.dim(),
  )?;
  let named = FloorInputs {
    pieces: None,
    features: vec![NamedFeatures {
      name: "gaze".into(),
      values: &features,
    }],
  };
  let floor = FloorSpec::Features { name: "gaze".into() };
  let on = |rows: &[usize]| {
    cache.ranking(
      &floor,
      &gallery,
      &named,
      &Fit::TrainSplit { rows: rows.to_vec() },
      &Cancel::new(),
    )
  };

  assert_eq!(on(&train)?.outcome, Outcome::Created);
  assert_eq!(on(&train)?.outcome, Outcome::Hit);
  assert_eq!(on(&fewer)?.outcome, Outcome::Created, "another train split");

  Ok(())
}

#[test]
fn a_floor_remembers_the_rows_its_gallery_dropped() -> TestResult {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path())?;

  // The same labelled queries, offered with and without an unlabelled row.
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["A".into(), "B".into()],
    tasks: vec!["read".into()],
    subject: vec![0, 0, 0, 1, 1],
    task: vec![0; 5],
    stimulus: vec![1, 2, 0, 1, 2],
    length: vec![4, 5, 0, 4, 5],
    recording: None,
  })?;
  let universe = readings.all_rows();
  let plain = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0, 1], &universe)?;
  let with_gap = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0, 1, 2], &universe)?;
  let floor = FloorSpec::Length { tol: 0 };
  let cache = FloorCache::new(&store);
  let inputs = FloorInputs::default();

  let first = cache.ranking(&floor, &plain, &inputs, &Fit::None, &Cancel::new())?;
  let second = cache.ranking(&floor, &with_gap, &inputs, &Fit::None, &Cancel::new())?;

  assert_eq!((first.ranking.unlabelled, second.ranking.unlabelled), (0, 1));
  assert_eq!(second.outcome, Outcome::Created, "the dropped row is part of the basis");

  Ok(())
}
