//! A fold's gaze features are made once: the scorer of every seed's training and held-out evaluation reads one
//! `verdict.gaze` table, the same values the features had when each scorer made its own.

use the_store::{Cancel, Outcome, Store};
use the_verdict::artifacts::unit_readings;
use the_verdict::{gaze_features, has_gaze_route, stored_gaze};
use the_view::testing;

use super::Scorer;
use crate::contrastive::{Text, prepare};
use crate::testing::{HashedText, scratch_spec, word_recipe};

#[test]
fn a_fold_makes_its_gaze_features_once() -> Result<(), Box<dyn std::error::Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_reading_cohort(&store, "reading", 1)?;

  let cancel = Cancel::new();
  let mut tables = Vec::new();

  // Two seeds of fold 0, each loading its scorer twice: once to train, once for its held-out evaluation.
  for seed in [1, 2] {
    let spec = scratch_spec(&store, "reading", &["read"], word_recipe()?, 0, seed)?;
    let inputs = prepare(&store, &spec, Text::Provider(&HashedText), &cancel)?;

    assert!(has_gaze_route(&inputs.frame), "fixation epochs have a gaze route");

    for _ in 0..2 {
      let stored = unit_readings(&store, &inputs.view, &inputs.frame, &cancel)?;
      let made = gaze_features(&inputs.view, &inputs.frame, &stored.readings, &cancel)?;
      let scorer = Scorer::load(&store, &inputs, stored, &cancel)?;

      // Asked after the scorer: the scorer made the table or found it.
      let units = unit_readings(&store, &inputs.view, &inputs.frame, &cancel)?;
      let found = stored_gaze(&store, &inputs.view, &inputs.frame, &units, &cancel)?.ok_or("a gaze table")?;

      assert_eq!(found.outcome, Outcome::Hit);
      assert_eq!(scorer.gaze, made, "the scorer's features are the ones made in place");
      assert!(scorer.gaze.is_some());

      tables.push(found.key);
    }
  }

  println!("gaze tables: {tables:?}");
  assert_eq!(tables.len(), 4);
  assert!(
    tables.windows(2).all(|pair| pair[0] == pair[1]),
    "one table for the fold, made once"
  );

  Ok(())
}
