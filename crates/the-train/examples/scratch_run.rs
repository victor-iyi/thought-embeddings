//! Trains one scratch recipe on synthetic data from start to finish: the demo recipe on the positioned synthetic
//! readers, the first fold's held-out subject, seed 1, hashed text targets, on Flex (or `THE_DEVICE`). Then the
//! held-out evaluation, and both calls again to show they are store hits.
//!
//! ```sh
//! cargo run -p the-train --features testing --example scratch_run
//! ```

use std::error::Error;
use std::time::Instant;

use the_runs::artifacts::{SelectionRecord, read_json};
use the_store::{Cancel, Store};
use the_train::lifecycle::Outcome;
use the_train::recipe::{Exec, Recipe};
use the_train::testing::{DEMO_RECIPE, HashedText, scratch_spec, test_compute};
use the_view::testing;

/// Trains, evaluates, and does both again.
fn main() -> Result<(), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let compute = test_compute()?;
  let spec = scratch_spec(&store, "demo", &["listen", "read"], Recipe::parse(DEMO_RECIPE)?, 0, 1)?;
  let cancel = Cancel::new();

  println!("run {} on {}", spec.name(), compute.identity().id);
  println!("  held out {}, validated on {:?}", spec.held_out, spec.validation);

  let started = Instant::now();
  let outcome = the_train::run(&store, &spec, &compute, &Exec::default(), &HashedText, None, &cancel)?;
  let Outcome::Finished(run) = outcome else {
    return Err(format!("the first call should train the run; it ended {outcome:?}").into());
  };

  let selection: SelectionRecord = read_json(run.artifact(), "selection.json")?;
  println!(
    "trained in {:.1} s: record {}",
    started.elapsed().as_secs_f64(),
    run.key()
  );

  for evaluation in &selection.evaluations {
    println!(
      "  update {:>3}: validation rank percentile {:.4} (scorecard {})",
      evaluation.unit, evaluation.value, evaluation.scorecard
    );
  }

  if let Some(winner) = selection.winner {
    println!("  selected: update {} at {:.4}", winner.unit, winner.value);
  }

  let report = the_train::evaluate(&store, &run, &compute, &cancel)?;
  println!("held-out report {} ({:?})", report.key(), report.outcome());
  println!("  {}", report.headline());

  for line in &report.report().notes.floors_missing {
    println!("  not computed: {line}");
  }

  println!("  gaze: {:?}", report.report().notes.gaze);

  let again = the_train::run(&store, &spec, &compute, &Exec::default(), &HashedText, None, &cancel)?;
  let report_again = the_train::evaluate(&store, &run, &compute, &cancel)?;

  println!(
    "again: the run is a hit: {}; the report is {:?}",
    matches!(again, Outcome::Hit(_)),
    report_again.outcome()
  );

  Ok(())
}
