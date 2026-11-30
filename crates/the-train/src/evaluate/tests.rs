//! The held-out scoring path refuses a model fit that declares the held-out subject as trained on, and the inputs a
//! worker hands in embed as the rebuilt ones do.

use the_store::{Cancel, Outcome, Store};
use the_verdict::artifacts::unit_readings;
use the_verdict::{Embeddings, ModelFit, Normalised, VerdictError};
use the_view::{Role, testing};

use super::embed::held_out;
use crate::contrastive::{Ask, LoadedModel, Scorer, Text, Weights, prepare, rebuilt, run_with};
use crate::error::TrainError;
use crate::lifecycle::Outcome as RunOutcome;
use crate::recipe::{Exec, Recipe};
use crate::testing::{DEMO_RECIPE, HashedText, scratch_spec, test_compute};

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
