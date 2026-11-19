//! The whole path runs on any dataset the IR lowers: planned from the demo catalogue, trained, paused, resumed and
//! evaluated on the positioned synthetic readers (`demo`) and on cued trials (`demo-trials`: no words, no gaze, class
//! labels, 1 kHz), with nothing in the trainer naming either.
//!
//! On each: the run key the plan computed is the key the run publishes; a second run is a hit and a second evaluation
//! is a hit; every run writes `time/evaluate_ms`; the report says what it could not compute; and each stored
//! embedding row of a training or validation unit is its unit's, checked by embedding the unit again on its own
//! through a training frame (which holds no held-out unit, so the held-out rows are not checked here).
//!
//! On positioned readers of fixated words (`reading`), the gaze route runs: validation selects on the length-banded
//! text gallery with the gaze floor on every card, the held-out report floors gaze on each gallery and fits the
//! length probe, and a fixed window makes every gaze duration that window.

use std::error::Error;
use std::sync::Arc;
use std::time::Duration;

use burn::module::Module;
use the_compute::NUMERICS_EPOCH;
use the_ir::Requirement;
use the_nn::batch::FitOp;
use the_nn::config::ModelConfig;
use the_nn::harmonics::MontageBasis;
use the_nn::model::{Mode, Model};
use the_nn::weights::from_bpk;
use the_runs::RunReader;
use the_runs::artifacts::{SelectionRecord, read_json};
use the_runs::event::Event;
use the_runs::live::State;
use the_store::{Cancel, Outcome as Made, Store};
use the_train::catalog::{Catalog, PlanOptions, Protocol, Scope};
use the_train::feed::{Feed, FeedOptions, FeedSource};
use the_train::guard::TrainFrame;
use the_train::keys::RunSpec;
use the_train::lifecycle::{FinishedRun, Outcome};
use the_train::recipe::{Exec, Recipe};
use the_train::sampler::sampler;
use the_train::testing::{
  DEMO_RECIPE, HASHED_DIM, HashedText, demo_catalogue, demo_stores, pause_once_at, test_compute,
};
use the_verdict::artifacts::report::GazeNote;
use the_verdict::{FloorOutcome, FloorSpec, GAZE_WIDTH, GazeFeatures, Readings, Scorecard, gaze_features};
use the_view::{Role, View, testing};

type TestResult = Result<(), Box<dyn Error>>;

// Measured on Flex with this build: a reading embedded alone and inside a batch of others differs by at most 8.9e-8,
// while two different units' rows differ by at least 3.4e-5 (readers) and 3.2e-4 (trials). The tolerance sits
// between the two.
/// The largest difference allowed between a unit's stored row and the row it embeds to on its own.
const SAME_ROW: f32 = 1e-6;

/// A store holding both demo datasets: `cap_readers` as `demo` and `cap_trial_cohort` as `demo-trials`.
fn demo_store() -> Result<(tempfile::TempDir, Store), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  demo_stores(&store)?;

  Ok((root, store))
}

/// Trains `spec`, pausing it once (at its third update) and resuming it from another thread.
fn train_with_a_pause(store: &Store, spec: &RunSpec, key: the_store::Key) -> Result<FinishedRun, Box<dyn Error>> {
  let compute = test_compute()?;
  let exec = Exec::default();
  let cancel = Cancel::new();
  let (hook, answers) = pause_once_at(store, key, 3, Duration::from_millis(50));

  let outcome = the_train::contrastive::run_with(store, spec, &compute, &exec, &HashedText, &cancel, |lifecycle| {
    lifecycle.with_unit_cadence(1).with_hook(hook)
  })?;

  let (paused, resumed) = answers.recv_timeout(Duration::from_secs(60))?;
  assert_eq!(paused?, State::Paused, "the pause is answered once parked");
  assert_eq!(resumed?, State::Running, "the resume continues the run");

  match outcome {
    Outcome::Finished(run) => Ok(run),
    other => Err(format!("the run ended {other:?}").into()),
  }
}

/// Checks that every held-out embedding row of `run` is its unit's: each unit the training frame holds is embedded
/// again on its own by the selected weights, and its stored row is the closest and equal.
fn rows_follow_units(store: &Store, run: &FinishedRun, spec: &RunSpec) -> TestResult {
  let compute = test_compute()?;
  let stored = the_train::embed(store, run, &[Role::Train, Role::Validation], &compute, &Cancel::new())?;

  let recipe = &spec.recipe;
  let tasks: Vec<&str> = spec.tasks.iter().map(String::as_str).collect();
  let view = View::open(store, &spec.dataset)?.tasks(&tasks)?;
  let epochs = view.epochs(&recipe.epoch("eeg")?)?;
  let masks = view.masks(&epochs, recipe.unit_kind())?;
  let splits = view.splits(&spec.split()?)?;
  let fold = splits
    .folds()
    .iter()
    .position(|fold| fold.held_out == spec.held_out)
    .ok_or("the fold")?;
  let folded = view.frame(&epochs, &recipe.signal())?.fold(&masks, &splits, fold)?;
  let fitted = folded.fit(&recipe.fit_spec().ok_or("the demo recipes fit a z-score")?)?;

  let config = recipe.model.config();
  let ModelConfig::Encoder(encoder) = &config else {
    return Err("the demo recipes use the encoder".into());
  };
  let montage = MontageBasis::from_positions(folded.channels(), &folded.positions()?.xyz, encoder.degree)?;
  let built = Model::build(&config, &montage, folded.rate_hz(), HASHED_DIM, spec.seed, &compute)?;
  let bytes = std::fs::read(run.artifact().path("selected/model.bpk")?)?;
  let model = from_bpk(built, &bytes, &compute)?.0.valid();

  let frame = Arc::new(TrainFrame::new(folded, &splits)?);
  let source = FeedSource::new(Arc::clone(&frame), Some(&fitted))?;
  let plans = sampler(&frame, &recipe.sampler, spec.seed)?;
  let mut feed = Feed::start(
    source,
    plans,
    (0, 0),
    &FeedOptions::from_recipe(recipe, spec.seed),
    &compute,
  )?;
  let fit = FitOp::new(feed.source().fit_tables(), &compute)?;

  let dim = stored.dim;
  let rows: Vec<&[f32]> = stored.vectors.chunks(dim).collect();
  let mut worst = 0.0_f32;
  let mut gap = f32::MAX;

  for (at, &unit) in stored.units.iter().enumerate() {
    let (batch, _) = feed.batch_of(&[unit])?;
    let alone = model
      .encode(&batch, &fit, Mode::Evaluate)
      .into_data()
      .convert::<f32>()
      .try_into_vec::<f32>()
      .map_err(|error| format!("{error:?}"))?;
    let distance = |row: &[f32]| {
      row
        .iter()
        .zip(&alone)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max)
    };

    worst = worst.max(distance(rows[at]));

    for (other, row) in rows.iter().enumerate().filter(|(other, _)| *other != at) {
      if stored.units[other] != unit {
        gap = gap.min(distance(row));
      }
    }
  }

  println!(
    "{}: {} rows; own row at most {worst:.3e} away, any other at least {gap:.3e}",
    spec.dataset,
    rows.len()
  );
  assert!(worst <= SAME_ROW, "a stored row is its unit's: {worst:.3e}");
  assert!(gap > worst, "no other unit's row is as close as its own");

  Ok(())
}

/// Plans `experiment` on `dataset` (one seed, every fold), then runs, pauses, resumes and evaluates its first run.
fn whole_path(store: &Store, experiment: &str, dataset: &str) -> TestResult {
  let catalog = Catalog::read(&demo_catalogue())?;
  let options = PlanOptions {
    arms: Some(vec!["base".to_owned()]),
    seeds: Some(vec![1]),
    ..PlanOptions::default()
  };
  let cancel = Cancel::new();

  let plan = the_train::plan(store, &catalog, experiment, dataset, &options, &HashedText, &cancel)?;
  let again = the_train::plan(store, &catalog, experiment, dataset, &options, &HashedText, &cancel)?;

  assert_eq!(plan, again, "a plan made twice is the same plan");
  assert!(plan.runs.len() >= 4, "every fold of the protocol: {}", plan.runs.len());
  assert_eq!(
    store.pinned(&the_runs::plan::pin_name(experiment, dataset, "loso"))?,
    Some(plan.key)
  );

  let planned = &plan.runs[0];
  let run = train_with_a_pause(store, &planned.spec, planned.key)?;

  assert_eq!(run.key(), planned.key, "the key the plan computed is the run's");

  let card: serde_json::Value = read_json(run.artifact(), "card.json")?;
  assert_eq!(card["pauses"], 1, "the record counts the pause");

  let compute = test_compute()?;
  let exec = Exec::default();
  let hit = the_train::run(store, &planned.spec, &compute, &exec, &HashedText, None, &cancel)?;
  assert!(matches!(hit, Outcome::Hit(_)), "a second run is a hit: {hit:?}");

  let reader = RunReader::open(store, &run.key(), NUMERICS_EPOCH)?;
  let timed = reader.lines().iter().any(|read| {
    matches!(&read.line.event, Event::Scalars { v, .. } if v.keys().any(|name| name.as_str() == "time/evaluate_ms"))
  });
  assert!(timed, "the run writes time/evaluate_ms");

  let report = the_train::evaluate(store, &run, &compute, &cancel)?;
  let second = the_train::evaluate(store, &run, &compute, &cancel)?;
  let embeddings = the_train::embed(store, &run, &[Role::Test], &compute, &cancel)?;

  println!("{dataset}: {}", report.headline());
  println!("{dataset}: not computed {:?}", report.report().notes.floors_missing);

  assert_eq!(report.outcome(), Made::Created);
  assert_eq!(
    (second.outcome(), embeddings.outcome),
    (Made::Hit, Made::Hit),
    "a second evaluation finds both"
  );
  assert_eq!(report.key(), second.key());
  assert_eq!(report.report().record.0, run.key());
  assert_eq!(report.report().record.1, run.artifact().manifest.output);
  assert_eq!(
    report.report().notes.gaze,
    GazeNote::NoGazeRoute,
    "neither fixture's epochs carry gaze"
  );
  assert!(
    report
      .report()
      .notes
      .floors_missing
      .iter()
      .any(|line| line.starts_with("signature")),
    "hashed text has no piece counts, and the report says so"
  );
  assert!(
    report.report().cards.len() == planned.spec.recipe.eval.galleries.len(),
    "one card per gallery of [eval]"
  );
  assert!(
    report
      .card(report.report().cards.keys().next().ok_or("a card")?)
      .is_some()
  );
  assert!(!embeddings.units.is_empty() && embeddings.roles.iter().all(|role| *role == Some(Role::Test)));

  rows_follow_units(store, &run, &planned.spec)
}

#[test]
fn the_whole_path_runs_on_synthetic_readers() -> TestResult {
  let (_root, store) = demo_store()?;

  whole_path(&store, "demo", "demo")
}

#[test]
fn the_whole_path_runs_on_cued_trials_with_no_words_and_no_gaze() -> TestResult {
  let (_root, store) = demo_store()?;

  whole_path(&store, "demo-trials", "demo-trials")
}

/// Trains `spec` to its end with no pause.
fn train_straight(store: &Store, spec: &RunSpec) -> Result<FinishedRun, Box<dyn Error>> {
  let compute = test_compute()?;

  match the_train::run(
    store,
    spec,
    &compute,
    &Exec::default(),
    &HashedText,
    None,
    &Cancel::new(),
  )? {
    Outcome::Finished(run) => Ok(run),
    other => Err(format!("the run ended {other:?}").into()),
  }
}

#[test]
fn a_fixed_window_run_trains_on_epochs_of_one_length() -> TestResult {
  let (_root, store) = demo_store()?;
  let recipe = Recipe::parse(DEMO_RECIPE)?.with("view.window", serde_json::json!({ "onset_ms": [0, 200] }))?;
  let spec = the_train::testing::scratch_spec(&store, "demo", &["listen", "read"], recipe, 0, 1)?;

  // The frame the run packs from, built as the run builds it.
  let view = View::open(&store, "demo")?.tasks(&["listen", "read"])?;
  let epochs = view.epochs(&spec.recipe.epoch("eeg")?)?;
  let masks = view.masks(&epochs, spec.recipe.unit_kind())?;
  let splits = view.splits(&spec.split()?)?;
  let fold = splits
    .folds()
    .iter()
    .position(|fold| fold.held_out == spec.held_out)
    .ok_or("the fold")?;
  let frame = TrainFrame::new(
    view
      .frame(&epochs, &spec.recipe.signal())?
      .fold(&masks, &splits, fold)?,
    &splits,
  )?;

  let mut lengths: Vec<u32> = frame.epochs().iter().map(|&row| frame.length(row)).collect();
  lengths.sort_unstable();
  lengths.dedup();

  assert_eq!(lengths.len(), 1, "every packed epoch has one length: {lengths:?}");
  assert_eq!(lengths[0], 50, "200 ms at 250 Hz");

  // And the run itself trains on it to its record, every training and validation unit embedded.
  let run = train_straight(&store, &spec)?;
  let compute = test_compute()?;
  let stored = the_train::embed(&store, &run, &[Role::Train, Role::Validation], &compute, &Cancel::new())?;
  let mut units = frame.train().to_vec();
  units.extend(frame.validation());
  units.sort_unstable();

  println!(
    "fixed window: {} units embedded by run {}",
    stored.units.len(),
    run.key()
  );
  assert_eq!(
    stored.units, units,
    "the run embedded every unit of the frame it packed"
  );

  Ok(())
}

#[test]
fn cued_trials_resampled_to_250_hz_train_and_evaluate() -> TestResult {
  let (_root, store) = demo_store()?;
  let recipe = Recipe::parse(the_train::testing::DEMO_TRIALS_RECIPE)?.with("view.rate_hz", serde_json::json!(250))?;
  let spec = the_train::testing::scratch_spec(&store, "demo-trials", &["cued"], recipe, 0, 1)?;

  let view = View::open(&store, "demo-trials")?.tasks(&["cued"])?;
  let epochs = view.epochs(&spec.recipe.epoch("eeg")?)?;
  let rate = view.frame(&epochs, &spec.recipe.signal())?.rate_hz();
  assert!(
    (rate - 250.0).abs() < 1e-9,
    "the 1 kHz trials are resampled to 250 Hz: {rate}"
  );

  let run = train_straight(&store, &spec)?;
  let compute = test_compute()?;
  let report = the_train::evaluate(&store, &run, &compute, &Cancel::new())?;

  println!("resampled trials: {}", report.headline());
  assert_eq!(report.report().notes.gaze, GazeNote::NoGazeRoute, "trials have no gaze");
  assert!(!report.report().cards.is_empty(), "every gallery is scored");

  Ok(())
}

// Gaze features are 136 values per reading, and Verdict maps them to texts only with at least as many training
// readings that read a text. Fold 0 of four readers trains on one of them, who reads the three sentences 46 times
// over: 138 training readings.
/// How many times each reader reads the sentences in the store whose gaze is mapped to texts.
const MAPPED_REPEATS: usize = 46;

/// A store holding `cap_reading_cohort` as `reading`: four positioned readers of fixated words, one task `read`, each
/// reading the sentences `repeats` times over.
fn reading_store(repeats: usize) -> Result<(tempfile::TempDir, Store), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort(&store, "reading", repeats)?;

  Ok((root, store))
}

/// The demo recipe on fixated words: one epoch per fixated word, selected on the length-banded text gallery, scored
/// on that gallery too, with the length probe.
fn word_recipe() -> Result<Recipe, Box<dyn Error>> {
  let band = serde_json::json!({ "kind": "text_length_band", "tol": 1 });

  Ok(
    Recipe::parse(DEMO_RECIPE)?
      .with("view.kind", serde_json::json!("fixation"))?
      .with("select.gallery", band.clone())?
      .with(
        "eval.galleries",
        serde_json::json!([{ "kind": "text" }, band, { "kind": "cross_reader" }]),
      )?
      .with("eval.probes", serde_json::json!(["length"]))?,
  )
}

/// Whether `floors` hold the gaze features' floor of the kind `text` says: mapped to texts, or compared as readings.
fn has_gaze_floor(floors: &[FloorOutcome], text: bool) -> bool {
  floors.iter().any(|outcome| match &outcome.floor {
    FloorSpec::FeaturesToText { name, .. } => text && name == "gaze",
    FloorSpec::Features { name } => !text && name == "gaze",
    _ => false,
  })
}

/// Trains fold 0 of the word recipe on `store`'s `reading` and makes its held-out report.
fn word_run(store: &Store) -> Result<(RunSpec, FinishedRun, the_train::Report), Box<dyn Error>> {
  let spec = the_train::testing::scratch_spec(store, "reading", &["read"], word_recipe()?, 0, 1)?;
  let run = train_straight(store, &spec)?;
  let report = the_train::evaluate(store, &run, &test_compute()?, &Cancel::new())?;

  println!("fixated words: {}", report.headline());
  println!("fixated words: not computed {:?}", report.report().notes.floors_missing);
  println!("fixated words: probes {:?}", report.report().probes);

  assert_eq!(
    report.report().notes.gaze,
    GazeNote::Floored,
    "fixation epochs have a gaze route"
  );
  assert_eq!(
    report.report().cards.len(),
    spec.recipe.eval.galleries.len(),
    "one card per gallery of [eval]"
  );
  assert!(
    report.report().cards.contains_key("text_length_band:1"),
    "the length-banded gallery is scored"
  );

  Ok((spec, run, report))
}

#[test]
fn a_run_on_fixated_words_floors_gaze_in_validation_and_in_its_held_out_report() -> TestResult {
  let (_root, store) = reading_store(MAPPED_REPEATS)?;
  let (_, run, report) = word_run(&store)?;

  // Every validation card, read back from the scorecard its evaluation names, floors gaze mapped to texts.
  let selection: SelectionRecord = read_json(run.artifact(), "selection.json")?;
  assert!(!selection.evaluations.is_empty(), "the run validated");

  for evaluation in &selection.evaluations {
    let artifact = store
      .get(&evaluation.scorecard)?
      .ok_or("the scorecard a validation names is stored")?;
    let card: Scorecard = serde_json::from_slice(&std::fs::read(artifact.path("scorecard.json")?)?)?;

    for metric in &card.metrics {
      assert!(
        has_gaze_floor(&metric.floors, true),
        "validation at update {} lists features_to_text:gaze on {:?}",
        evaluation.unit,
        metric.name
      );
    }
  }

  // The held-out report: the gaze floor on every gallery, and the length probe fitted.
  let verdict = report.report();

  for (label, (_, card)) in &verdict.cards {
    let text = label.starts_with("text");

    for metric in &card.metrics {
      assert!(
        has_gaze_floor(&metric.floors, text),
        "gallery {label} lists the gaze floor on {:?}",
        metric.name
      );
    }
  }

  assert!(
    verdict.probes.iter().any(|probe| probe.target == "length"),
    "the length probe runs on words: {:?}",
    verdict.probes
  );
  assert!(
    !verdict
      .notes
      .floors_missing
      .iter()
      .any(|line| line.starts_with("probe length") || line.starts_with("features_to_text")),
    "no line says the length probe or the gaze map could not run"
  );

  Ok(())
}

#[test]
fn a_fold_too_small_to_map_gaze_to_texts_trains_and_says_so() -> TestResult {
  let (_root, store) = reading_store(1)?;
  let (_, _, report) = word_run(&store)?;
  let verdict = report.report();

  // Three training readings cannot fit the map: the reader gallery still floors gaze, the text galleries do not
  // list the map, and the report says why.
  for (label, (_, card)) in &verdict.cards {
    let text = label.starts_with("text");

    for metric in &card.metrics {
      assert_eq!(
        has_gaze_floor(&metric.floors, text),
        !text,
        "gallery {label}, {:?}: the gaze floor only where it can run",
        metric.name
      );
    }
  }

  assert!(
    verdict
      .notes
      .floors_missing
      .iter()
      .any(|line| line == "features_to_text:gaze: 3 training readings with a text cannot fit 136 gaze features"),
    "the report names the map it could not fit: {:?}",
    verdict.notes.floors_missing
  );

  Ok(())
}

#[test]
fn a_run_fitted_by_enrollment_on_fixated_words_asks_for_no_gaze_floor_and_says_why() -> TestResult {
  let (_root, store) = reading_store(1)?;
  let recipe = word_recipe()?.with("fit.kind", serde_json::json!("euclidean"))?;
  let protocol = Protocol {
    name: "enrollment".to_owned(),
    scope: Scope::Within,
    description: "Each subject's own calibration stimuli fit the alignment; the rest are scored".to_owned(),
    requires: vec![Requirement::parse("subjects.multi")?],
    min_subjects: 4,
    validation: 2,
    split_seed: 0,
    percent: Some(34),
  };
  let splits = View::open(&store, "reading")?
    .tasks(&["read"])?
    .splits(&protocol.split(&recipe)?)?;
  let fold = splits.folds().first().ok_or("a fold")?;
  let spec = RunSpec {
    experiment: "scratch".to_owned(),
    arm: "base".to_owned(),
    scratch: true,
    recipe,
    dataset: "reading".to_owned(),
    tasks: vec!["read".to_owned()],
    protocol,
    held_out: fold.held_out.clone(),
    validation: fold.validation.clone(),
    seed: 1,
  };

  // The run trains: every validation card is made without a gaze floor, since none can be on its fit.
  let run = train_straight(&store, &spec)?;
  let selection: SelectionRecord = read_json(run.artifact(), "selection.json")?;
  assert!(!selection.evaluations.is_empty(), "the run validated");

  for evaluation in &selection.evaluations {
    let artifact = store.get(&evaluation.scorecard)?.ok_or("the validation's scorecard")?;
    let card: Scorecard = serde_json::from_slice(&std::fs::read(artifact.path("scorecard.json")?)?)?;

    for metric in &card.metrics {
      assert!(
        !has_gaze_floor(&metric.floors, true) && !has_gaze_floor(&metric.floors, false),
        "validation at update {} lists no gaze floor on {:?}",
        evaluation.unit,
        metric.name
      );
    }
  }

  // Its held-out report: no gallery lists a gaze floor, and the report says why.
  let report = the_train::evaluate(&store, &run, &test_compute()?, &Cancel::new())?;
  let verdict = report.report();

  assert_eq!(
    verdict.cards.len(),
    spec.recipe.eval.galleries.len(),
    "one card per gallery"
  );

  for (label, (_, card)) in &verdict.cards {
    for metric in &card.metrics {
      assert!(
        !has_gaze_floor(&metric.floors, true) && !has_gaze_floor(&metric.floors, false),
        "gallery {label} lists no gaze floor on {:?}",
        metric.name
      );
    }
  }

  assert_eq!(
    verdict.notes.gaze,
    GazeNote::FitNotOnTrain,
    "the epochs carry gaze, but the fit is not on the train split"
  );
  assert!(
    verdict
      .notes
      .floors_missing
      .iter()
      .any(|line| line == "gaze: the gaze floors need a fit on the train split; this run's fit is by enrollment"),
    "the report names the floor it could not ask for: {:?}",
    verdict.notes.floors_missing
  );

  Ok(())
}

/// The gaze features of fold 0 of `recipe` on `reading`, built from the frame a run of it packs.
fn gaze_of(store: &Store, recipe: Recipe) -> Result<GazeFeatures, Box<dyn Error>> {
  let spec = the_train::testing::scratch_spec(store, "reading", &["read"], recipe, 0, 1)?;
  let view = View::open(store, "reading")?.tasks(&["read"])?;
  let epochs = view.epochs(&spec.recipe.epoch("eeg")?)?;
  let masks = view.masks(&epochs, spec.recipe.unit_kind())?;
  let splits = view.splits(&spec.split()?)?;
  let fold = splits
    .folds()
    .iter()
    .position(|fold| fold.held_out == spec.held_out)
    .ok_or("the fold")?;
  let frame = view
    .frame(&epochs, &spec.recipe.signal())?
    .fold(&masks, &splits, fold)?;
  let cancel = Cancel::new();
  let units = Readings::from_units(&view, &frame, &cancel)?;

  Ok(gaze_features(&view, &frame, &units, &cancel)?.ok_or("fixation epochs have a gaze route")?)
}

/// Column `at` of every row of `gaze`.
fn column(gaze: &GazeFeatures, at: usize) -> Vec<f64> {
  let (rows, _) = gaze.values.as_slice().as_chunks::<GAZE_WIDTH>();

  rows.iter().map(|row| row[at]).collect()
}

#[test]
fn under_a_fixed_window_every_gaze_duration_is_the_window() -> TestResult {
  /// The mean, deviation, minimum and maximum of a unit's epoch durations, in seconds.
  const DURATIONS: [usize; 4] = [4, 5, 6, 7];

  let (_root, store) = reading_store(1)?;
  let recorded = gaze_of(&store, word_recipe()?)?;
  let fixed = gaze_of(
    &store,
    word_recipe()?.with("view.window", serde_json::json!({ "onset_ms": [0, 200] }))?,
  )?;

  // The recorded fixations last 40 or 50 rows at 500 Hz, so their durations differ across and within units.
  let spread = |values: &[f64]| {
    values.iter().copied().fold(f64::NEG_INFINITY, f64::max) - values.iter().copied().fold(f64::INFINITY, f64::min)
  };
  assert!(
    spread(&column(&recorded, DURATIONS[0])) > 0.0,
    "the recorded durations vary"
  );

  // A 200 ms window gives every epoch one length: each unit's durations are that window and do not vary.
  for at in DURATIONS {
    let values = column(&fixed, at);
    let expected = if at == DURATIONS[1] { 0.0 } else { 0.2 };

    assert!(
      values.iter().all(|value| (value - expected).abs() < 1e-12),
      "duration column {at} is {expected} for every unit: {values:?}"
    );
  }

  Ok(())
}
