//! The held-out scoring path refuses a model fit that declares the held-out subject as trained on.

use the_store::{Cancel, Store};
use the_verdict::artifacts::unit_readings;
use the_verdict::{Embeddings, ModelFit, Normalised, VerdictError};
use the_view::{Role, testing};

use crate::contrastive::{Ask, Scorer, Text, prepare};
use crate::error::TrainError;
use crate::recipe::Recipe;
use crate::testing::{DEMO_RECIPE, HashedText, scratch_spec};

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
