//! Drives the trainer with a bandit, the boundary with reinforcement learning: two arms with fixed win rates, an
//! epsilon-greedy policy as two floats, one unit per environment step. The lifecycle runs it as it runs every
//! program (states on the cadence, selection at each boundary, the record at the end), then the run's events are
//! read back through the one reader.
//!
//! Run it with `cargo run -p the-train --example bandit --features testing`. It works in a scratch store under the
//! workspace's `res/tmp`, removed at the end.

#![expect(
  clippy::result_large_err,
  reason = "a program's build closure returns the crate's `TrainError`, as `Lifecycle::run` takes it"
)]

use std::time::Duration;

use the_runs::RunReader;
use the_runs::event::Event;
use the_store::{Cancel, Store};
use the_train::lifecycle::{Lifecycle, Outcome, SelectionRule, Unit};
use the_train::recipe::Exec;
use the_train::testing::{Bandit, EPOCH, identity};

/// Steps the bandit takes.
const STEPS: u64 = 400;

/// Steps between two evaluations.
const EVERY: u64 = 50;

/// The seed of the arms and of every draw.
const SEED: u64 = 7;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let res = the_store::workspace_res()?.ok_or("run the example inside the workspace")?;
  let scratch = res.join("tmp");
  std::fs::create_dir_all(&scratch)?;
  let root = tempfile::tempdir_in(&scratch)?;

  let store = Store::open(root.path())?;
  let (exec, cancel) = (Exec::default(), Cancel::new());
  let run = identity(&store, "bandit", Unit::EnvStep, SelectionRule::default())?;
  let key = run.key();

  // A step sleeps 5 ms, so the run lasts about two seconds: long enough for `episode` lines and several states.
  let bandit = Bandit::new(SEED, STEPS, EVERY).sleeping(Duration::from_millis(5));
  let [left, right] = bandit.rates();
  println!("arms win with p = {left:.3} and {right:.3}; {STEPS} steps, evaluated every {EVERY}");

  // A state every 100 ms instead of every ten minutes, so a short run still writes several segments.
  let outcome = Lifecycle::new(&store, &exec, &cancel)
    .with_cadence(Duration::from_millis(100))
    .run(run, move |_| Ok(Box::new(bandit)))?;

  let Outcome::Finished(finished) = outcome else {
    return Err(format!("the run did not finish: {outcome:?}").into());
  };
  println!("record {}", finished.key());

  let reader = RunReader::open(&store, &key, EPOCH)?;

  for read in reader.lines() {
    let line = &read.line;

    // A score line carries a whole Verdict scorecard; its size stands in for it here.
    if let Event::Score {
      label, scorecard, card, ..
    } = &line.event
    {
      println!(
        "{{\"k\":\"score\",\"seq\":{},\"u\":{},\"label\":\"{label}\",\"scorecard\":\"{scorecard}\",\"card\":\"{} bytes\"}}",
        line.seq,
        line.u,
        card.get().len()
      );
    } else {
      println!("{}", String::from_utf8_lossy(&line.encode()?).trim_end());
    }
  }

  Ok(())
}
