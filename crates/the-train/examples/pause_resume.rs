//! Pauses a run, resumes it, and shows that nothing was lost: the demo recipe on synthetic cued trials (no words, no
//! gaze, class labels as the text) is paused at its third update from another thread, parked, resumed, and finished;
//! the same run uninterrupted in a second store ends on the same weights and the same selection.
//!
//! ```sh
//! cargo run -p the-train --features testing --example pause_resume
//! ```

use std::error::Error;
use std::time::Duration;

use the_runs::artifacts::{SelectionRecord, read_json};
use the_store::{Cancel, Store};
use the_train::lifecycle::{FinishedRun, Outcome};
use the_train::recipe::{Exec, Recipe};
use the_train::testing::{DEMO_TRIALS_RECIPE, HashedText, pause_once_at, scratch_spec, test_compute};
use the_view::testing;

/// The update after which the run is paused.
const PAUSE_AT: u64 = 3;

/// Trains the run in a fresh store, pausing it once when `pause` is set.
fn train(pause: bool) -> Result<(tempfile::TempDir, FinishedRun), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_trial_cohort(&store, "demo-trials")?;

  let compute = test_compute()?;
  let spec = scratch_spec(
    &store,
    "demo-trials",
    &["cued"],
    Recipe::parse(DEMO_TRIALS_RECIPE)?,
    0,
    1,
  )?;
  let (exec, cancel) = (Exec::default(), Cancel::new());
  let key = the_train::contrastive::run_key(&store, &spec, &HashedText, &cancel)?;
  let (hook, answers) = pause_once_at(&store, key, PAUSE_AT, Duration::from_millis(200));

  let outcome = the_train::contrastive::run_with(&store, &spec, &compute, &exec, &HashedText, &cancel, |lifecycle| {
    let lifecycle = lifecycle.with_unit_cadence(1);

    if pause { lifecycle.with_hook(hook) } else { lifecycle }
  })?;

  if pause {
    let (paused, resumed) = answers.recv_timeout(Duration::from_secs(60))?;
    println!("  paused: {:?}", paused?);
    println!("  resumed: {:?}", resumed?);
  }

  match outcome {
    Outcome::Finished(run) => Ok((root, run)),
    other => Err(format!("the run ended {other:?}").into()),
  }
}

/// Trains the run paused and uninterrupted, and compares them.
fn main() -> Result<(), Box<dyn Error>> {
  println!("paused at update {PAUSE_AT} and resumed:");
  let (_paused_root, paused) = train(true)?;
  println!("uninterrupted:");
  let (_straight_root, straight) = train(false)?;

  let card: serde_json::Value = read_json(paused.artifact(), "card.json")?;
  let read = |run: &FinishedRun| -> Result<(SelectionRecord, Vec<u8>), Box<dyn Error>> {
    Ok((
      read_json(run.artifact(), "selection.json")?,
      std::fs::read(run.artifact().path("selected/model.bpk")?)?,
    ))
  };
  let ((paused_selection, paused_model), (straight_selection, straight_model)) = (read(&paused)?, read(&straight)?);

  println!("the paused run's record counts {} pause(s)", card["pauses"]);
  println!("same run key: {}", paused.key() == straight.key());
  println!("same selection history: {}", paused_selection == straight_selection);
  println!("same selected weights: {}", paused_model == straight_model);

  Ok(())
}
