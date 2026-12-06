//! Scorecards in the store: a sweep that stops resumes fold by fold, every input of a scoring is in its key, floors
//! are shared by everything that ranks the same gallery, the key is the artifact's, and cards read back.

mod common;

use std::error::Error;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::fold::TestResult;
use common::{Cohort, reading_cohort};
use the_store::{Cancel, Outcome, Store};
use the_verdict::{
  Bootstrap, CachedScorecard, Cosine, Embeddings, Fit, FloorCache, FloorInputs, FloorSpec, Gallery, GallerySpec,
  MetricName, ModelFit, NamedFeatures, Normalised, ReadingColumns, Readings, Scorecard, ScorecardRequest,
  ScoringContext, VerdictError, cached_scorecard, column_readings, evaluate,
};
use the_view::testing;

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
      targets: None,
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

#[test]
fn the_cached_scorecards_key_is_its_artifacts_key() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  let cohort = common::reading_cohort(3, 6, 0.4)?;
  let readings = &cohort.readings;
  let vectors = Normalised::new(cohort.embeddings.clone());
  let gallery = Gallery::cross_reader(
    GallerySpec::CrossReader,
    readings,
    &readings.rows_of(0),
    &readings.all_rows(),
  )?;
  let (readings_key, _) = column_readings(&store, readings)?;
  let floors = [FloorSpec::Length { tol: 0 }];
  let inputs = FloorInputs::default();
  let context = ScoringContext::default();
  let request = ScorecardRequest {
    readings_key,
    gallery: &gallery,
    readings,
    query_vectors: vectors.digest(),
    universe_vectors: vectors.digest(),
    floors: &floors,
    inputs: &inputs,
    context: &context,
  };
  let source = || Cosine::from_normalised(&gallery, &vectors, &vectors);

  let made = cached_scorecard(&store, &request, source, &Cancel::new())?;
  let found = cached_scorecard(&store, &request, source, &Cancel::new())?;

  assert_eq!((made.outcome, found.outcome), (Outcome::Created, Outcome::Hit));
  assert_eq!(made.key, found.key);

  let artifact = store.get(&made.key)?.ok_or("the key names a stored artifact")?;
  assert_eq!(artifact.manifest.recipe.kind, "verdict.scorecard");

  let stored: Scorecard = serde_json::from_slice(&std::fs::read(artifact.path("scorecard.json")?)?)?;
  assert_eq!(stored, made.card);

  Ok(())
}

/// A text gallery scored with no resamples, so every interval of the card is unknown (NaN, written `null`).
fn unknown_interval_card() -> Result<Scorecard, Box<dyn Error>> {
  let cohort = common::reading_cohort(3, 4, 0.2)?;
  let readings = &cohort.readings;
  let queries = readings.rows_of(0);
  let texts: Vec<u64> = (1_000..1_004).collect();
  let lengths = Gallery::text_lengths(readings, &texts);
  let gallery = Gallery::text(GallerySpec::Text, readings, &queries, &texts, &lengths)?;
  let text_vectors = Embeddings::new(
    (0..4)
      .flat_map(|text| (0..16).map(move |d| if d == text { 1.0 } else { 0.1 }))
      .collect(),
    16,
  )?;
  let cosine = Cosine::new(&gallery, &cohort.embeddings, &text_vectors)?;
  let inputs = FloorInputs::default();
  let floors = FloorSpec::defaults_for(gallery.spec(), &inputs);
  let context = ScoringContext {
    dataset: "synthetic".into(),
    fit: Fit::None,
    model: ModelFit::declared(["Z01", "Z02"]),
    bootstrap: Bootstrap {
      resamples: 0,
      level: 0.95,
      seed: 0,
    },
  };

  Ok(evaluate(
    &gallery,
    readings,
    &cosine,
    &floors,
    &inputs,
    &context,
    &Cancel::new(),
  )?)
}

// The blake3 of `unknown_interval_card` as JSON, first printed by the code before NaN fields could be read back, and
// re-taken when reader chance became the exchangeable stimuli's mean and the basis gained its presentation, when the
// card gained its bits bound, and when the per-query columns went back to the metrics' cut-offs.
/// The bytes the card was written as before this crate could read them.
const UNKNOWN_INTERVAL_CARD: &str = "52c62e510953e002154bb84e528afe6b69a0d376275a16d78c0010a4bccc2de7";

#[test]
fn a_scorecard_with_an_unknown_interval_reads_back() -> TestResult {
  let card = unknown_interval_card()?;
  let top1 = card.metric(MetricName::Top(1)).ok_or("top-1")?;

  assert!(
    top1.ci.low.is_nan() && top1.ci.high.is_nan(),
    "no resamples, no interval"
  );

  let json = serde_json::to_string(&card)?;
  assert!(json.contains(r#""low":null"#));

  let read: Scorecard = serde_json::from_str(&json)?;
  let read_top1 = read.metric(MetricName::Top(1)).ok_or("top-1")?;

  assert!(read_top1.ci.low.is_nan() && read_top1.ci.high.is_nan());
  assert!(read.metrics[0].floors.iter().all(|floor| floor.difference.low.is_nan()));
  assert_eq!(read_top1.value.to_bits(), top1.value.to_bits());

  Ok(())
}

#[test]
fn a_scorecard_written_before_this_change_reads_back_byte_identical_when_rewritten() -> TestResult {
  let json = serde_json::to_string(&unknown_interval_card()?)?;

  // Printed so a change of the bytes can be committed as the new digest (run with `--nocapture`).
  println!("unknown interval card: {}", blake3::hash(json.as_bytes()).to_hex());

  assert_eq!(
    blake3::hash(json.as_bytes()).to_hex().as_str(),
    UNKNOWN_INTERVAL_CARD,
    "the card is written as it was"
  );

  let read: Scorecard = serde_json::from_str(&json)?;

  assert_eq!(serde_json::to_string(&read)?, json);

  Ok(())
}
