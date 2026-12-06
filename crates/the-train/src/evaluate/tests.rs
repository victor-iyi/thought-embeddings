//! The held-out scoring path refuses a model fit that declares the held-out subject as trained on, the inputs a
//! worker hands in embed as the rebuilt ones do, readings a fold left out are cut before anything embeds them, and a
//! fold's gallery-only readings are embedded and scored as reader-gallery candidates, with and without.

use the_store::{Cancel, Outcome, Store};
use the_verdict::artifacts::{scored_readings, unit_readings};
use the_verdict::{Embeddings, ModelFit, Normalised, ReadingColumns, Readings, VerdictError};
use the_view::{Role, testing};

use super::embed::held_out;
use super::{GalleryReadings, any_positive, evaluate};
use crate::contrastive::{Ask, LoadedModel, Scorer, Text, Weights, prepare, rebuilt, run_with};
use crate::error::TrainError;
use crate::lifecycle::Outcome as RunOutcome;
use crate::recipe::{Exec, Recipe};
use crate::testing::{DEMO_RECIPE, HashedText, loso_stimulus, scratch_spec, scratch_spec_under, test_compute};

/// The tasks of the readers fixture.
const TASKS: [&str; 2] = ["listen", "read"];

#[test]
fn a_held_out_card_whose_fit_declares_the_held_out_subject_is_refused_by_verdict()
-> Result<(), Box<dyn std::error::Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let cancel = Cancel::new();
  let spec = scratch_spec(&store, "demo", &TASKS, Recipe::parse(DEMO_RECIPE)?, 0, 1)?;
  let inputs = prepare(&store, &spec, Text::Provider(&HashedText), &cancel)?;
  let stored = unit_readings(&store, &inputs.view, &inputs.frame, &cancel)?;
  let scorer = Scorer::load(&store, &inputs, stored, &cancel)?;

  let readings = &scorer.readings;
  let queries = readings.with_role(Role::Test);
  let everyone = readings.readings.all_rows();
  let dim = scorer.vectors.vectors.dim();
  #[expect(clippy::cast_precision_loss, reason = "small synthetic values")]
  let values = (0..readings.units.len() * dim)
    .map(|index| (index % 7) as f64 + 1.0)
    .collect();
  let embeddings = Normalised::new(Embeddings::new(values, dim)?);

  // What the held-out evaluation declares, and the same fold doctored to say it trained on the held-out subject.
  let honest = ModelFit::declared(scorer.subjects(&[Role::Train, Role::Validation]));
  let doctored = ModelFit::declared(scorer.subjects(&[Role::Train, Role::Validation, Role::Test]));
  let ask = |model| Ask {
    spec: spec.recipe.eval.galleries[0],
    queries: &queries,
    candidates: &everyone,
    model,
    resamples: spec.recipe.eval.resamples,
  };

  assert!(!queries.is_empty(), "the fold has held-out readings");
  scorer.card(&store, ask(&honest), &embeddings, &cancel)?;

  match scorer.card(&store, ask(&doctored), &embeddings, &cancel) {
    Err(TrainError::Verdict(VerdictError::FitSawQueries(reason))) => {
      println!("refused: {reason}");
      assert!(
        reason.contains(&format!("`{}`", spec.held_out)),
        "the refusal names the held-out subject: {reason}"
      );
    }
    other => return Err(format!("a fit declaring the held-out subject was scored: {other:?}").into()),
  }

  Ok(())
}

#[test]
fn held_out_inputs_handed_in_embed_as_rebuilt_ones() -> Result<(), Box<dyn std::error::Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let compute = test_compute()?;
  let cancel = Cancel::new();
  let spec = scratch_spec(&store, "demo", &TASKS, Recipe::parse(DEMO_RECIPE)?, 0, 1)?;
  let RunOutcome::Finished(run) = run_with(&store, &spec, &compute, &Exec::default(), &HashedText, &cancel, |l| l)?
  else {
    return Err("the run did not finish".into());
  };

  // What a worker holds: the run's inputs from its spec, under an `[exec]` that is not the record's (no key moves).
  let mut planned = spec.clone();
  planned.recipe.exec.log_every += 1;
  let given = prepare(&store, &planned, Text::Provider(&HashedText), &cancel)?;
  let rebuilt = rebuilt(&store, &run, &cancel)?;

  assert_eq!(given.key, run.key(), "the worker's inputs make the run's key");

  let held = held_out(&store, &run, Some(given), &compute, &cancel, None)?;

  assert_eq!(held.embeddings.outcome, Outcome::Created);
  assert_eq!(
    held.inputs.spec, rebuilt.spec,
    "the record's spec, its `[exec]` included"
  );
  assert_eq!(held.inputs.text.card, rebuilt.text.card, "the record's text card");
  assert_eq!(held.inputs.bill, rebuilt.bill);

  // The reference: the selected weights over the rebuilt inputs, embedded on their own.
  let mut model = LoadedModel::on(&run, &rebuilt, Weights::Selected, &compute)?;
  let reference = model.embed(&held.readings.readings.units, &cancel)?;
  let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<u32>>();

  assert_eq!(
    bits(&held.embeddings.vectors),
    bits(&reference),
    "the same vectors, bit for bit"
  );

  // The stored rows are found by their key; inputs of another run are not taken, and the record's are rebuilt.
  let other = scratch_spec(&store, "demo", &TASKS, Recipe::parse(DEMO_RECIPE)?, 0, 2)?;
  let foreign = prepare(&store, &other, Text::Provider(&HashedText), &cancel)?;
  let again = held_out(&store, &run, Some(foreign), &compute, &cancel, None)?;

  assert_eq!(again.embeddings.outcome, Outcome::Hit);
  assert_eq!(
    again.inputs.key,
    run.key(),
    "another run's inputs fall back to a rebuild"
  );
  assert_eq!(bits(&again.embeddings.vectors), bits(&reference));

  Ok(())
}

#[test]
fn readings_without_a_role_are_cut_and_keyed_apart() -> Result<(), Box<dyn std::error::Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let cancel = Cancel::new();
  let spec = scratch_spec(&store, "demo", &TASKS, Recipe::parse(DEMO_RECIPE)?, 0, 1)?;
  let inputs = prepare(&store, &spec, Text::Provider(&HashedText), &cancel)?;
  let stored = unit_readings(&store, &inputs.view, &inputs.frame, &cancel)?;

  // Every reading of this fold has a role: the readings pass as they are, under their own key.
  let whole = scored_readings(&store, &inputs.frame, stored.clone(), true)?;

  assert!(
    stored.readings.roles.iter().all(Option::is_some),
    "the fixture's fold leaves no unit out"
  );
  assert_eq!(whole.key, stored.key);
  assert_eq!(whole.readings.units, stored.readings.units);

  // The same readings with two units a fold left out, as a real fold does.
  let mut left_out = stored.clone();
  let dropped = [1, 4];

  for &row in &dropped {
    left_out.readings.roles[row] = None;
  }

  let cut = scored_readings(&store, &inputs.frame, left_out.clone(), true)?;
  let kept: Vec<usize> = (0..stored.readings.units.len())
    .filter(|row| !dropped.contains(row))
    .collect();

  assert_eq!(
    cut.readings.units,
    kept.iter().map(|&row| stored.readings.units[row]).collect::<Vec<u32>>(),
    "the units with a role, in order"
  );
  assert_eq!(
    cut.readings.roles,
    kept.iter().map(|&row| stored.readings.roles[row]).collect::<Vec<_>>()
  );
  assert_eq!(cut.readings.readings.len(), kept.len(), "one reading per kept unit");

  // Each kept reading keeps where it was presented: the position floor reads it.
  let places =
    |readings: &the_verdict::Readings, rows: &[usize]| rows.iter().map(|&row| readings.place(row)).collect::<Vec<_>>();
  let cut_rows: Vec<usize> = (0..kept.len()).collect();

  assert!(
    stored.readings.readings.place(0).is_some(),
    "the fixture records positions"
  );
  assert_eq!(
    places(&cut.readings.readings, &cut_rows),
    places(&stored.readings.readings, &kept),
    "the kept readings' places"
  );
  assert_ne!(cut.key, stored.key, "cut readings never share the whole set's key");
  assert_eq!(cut.outcome, Outcome::Created);

  let again = scored_readings(&store, &inputs.frame, left_out, true)?;

  assert_eq!(
    (again.key, again.outcome),
    (cut.key, Outcome::Hit),
    "the cut is made once"
  );

  Ok(())
}

#[test]
fn a_fold_that_holds_stimuli_out_scores_reader_galleries_with_and_without_its_gallery_only_readings()
-> Result<(), Box<dyn std::error::Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let compute = test_compute()?;
  let cancel = Cancel::new();
  let recipe = Recipe::parse(DEMO_RECIPE)?;
  let spec = scratch_spec_under(&store, "demo", &["read"], recipe, loso_stimulus(50), (0, 1))?;
  let RunOutcome::Finished(run) = run_with(&store, &spec, &compute, &Exec::default(), &HashedText, &cancel, |l| l)?
  else {
    return Err("the run did not finish".into());
  };

  // The other subjects' readings of the held-out stimuli have no role, and are embedded beside the fold's own.
  let held = held_out(&store, &run, None, &compute, &cancel, None)?;
  let gallery_only = held
    .readings
    .readings
    .roles
    .iter()
    .filter(|role| role.is_none())
    .count();

  assert!(gallery_only > 0, "the fold has gallery-only readings");
  assert_eq!(
    held.embeddings.units, held.readings.readings.units,
    "every scored reading is embedded"
  );

  let report = evaluate(&store, &run, &compute, &cancel)?;
  let (cards, notes) = (&report.report().cards, &report.report().notes);
  let without = GalleryReadings::Off.label("cross_reader");
  let (_, with_them) = cards.get("cross_reader").ok_or("the reader gallery, with them")?;
  let queries = &with_them.metrics[0].basis.queries;

  assert_eq!(notes.gallery_only_readings, gallery_only, "the report counts them");
  assert!(
    queries.scored > 0,
    "another reader of a held-out stimulus is a positive: {queries:?}"
  );

  // Without them a held-out stimulus has no other reader: the pairing is noted, nothing is scored, and no card or
  // missing floor stands for it.
  assert_eq!(notes.without.get("cross_reader"), Some(&without));
  assert!(!cards.contains_key(&without));
  assert!(notes.floors_missing.iter().all(|line| !line.contains("gallery-only")));

  // A text gallery's candidates are texts, which the gallery-only readings add none of: it is scored once.
  assert!(cards.contains_key("text"));
  assert!(!notes.without.contains_key("text"));

  assert!(report.headline().starts_with("cross_reader: "));
  assert_eq!(
    report.headline_with(GalleryReadings::Off),
    format!("{without}: nothing to score, no query has a positive")
  );

  Ok(())
}

#[test]
fn a_query_has_a_positive_only_in_another_subjects_reading_of_its_stimulus() -> Result<(), VerdictError> {
  // Rows: A reads 7 (the query), A reads 7 again, B reads 8, B reads 7, B reads no stimulus.
  let readings = Readings::new(ReadingColumns {
    subjects: vec!["A".into(), "B".into()],
    tasks: vec!["t".into()],
    subject: vec![0, 0, 1, 1, 1],
    task: vec![0; 5],
    stimulus: vec![7, 7, 8, 7, 0],
    length: vec![4; 5],
    recording: None,
  })?;

  assert!(
    !any_positive(&readings, &[0], &[0, 1, 2]),
    "its own subject's readings and other stimuli"
  );
  assert!(
    any_positive(&readings, &[0], &[0, 1, 2, 3]),
    "another subject read its stimulus"
  );
  assert!(
    !any_positive(&readings, &[4], &[0, 4]),
    "a query without a stimulus has none"
  );

  Ok(())
}
