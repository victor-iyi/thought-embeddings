//! Runs: train a planned run (a store hit on a rerun), evaluate it, its report as frames and text, and its training
//! scalars.

use std::fmt::Write as _;
use std::time::Instant;

use polars::prelude::{DataFrame, NamedFrom, Series};
use serde_json::Value;
use the::compute::NUMERICS_EPOCH;
use the::runs::RunReader;
use the::store::Key;
use the::train::{FinishedRun, Outcome, PlannedRun, Report, RunSpec};

use crate::context::Context;
use crate::error::{NbError, NbResult};
use crate::frames::{frame, short};
use crate::report::{CardRows, RunLabel};
use crate::stages::{Stage, StageOutcome};
use crate::status::Parity;

impl Context {
  /// Trains the planned run `run` on this context's device, or finds its record; a session stage spans it.
  ///
  /// # Errors
  ///
  /// [`NbError::Run`] when another process holds the run, another writer superseded it, or it stopped; and the
  /// errors of preparing its inputs and training.
  pub fn run(&self, run: &PlannedRun) -> NbResult<FinishedRun> {
    self.train(&run.spec, run.key)
  }

  /// Trains `spec` (key `key`) to its record, inside a stage labelled with the run.
  fn train(&self, spec: &RunSpec, key: Key) -> NbResult<FinishedRun> {
    self.runtime()?;

    let hex = key.to_hex();
    let stage = Stage::open_in(
      self.env.session.as_deref(),
      "run",
      &[
        ("experiment", &spec.experiment),
        ("dataset", &spec.dataset),
        ("run", &hex),
      ],
    )?;
    let resumed =
      the::train::find_finished(&self.store, &key)?.is_none() && the::train::stopped_spec(&self.store, &key)?.is_some();
    let exec = spec.recipe.exec.clone();
    let started = Instant::now();
    let probe = Some(the::dash::probe::system());

    let outcome = the::train::run(
      &self.store,
      spec,
      &self.compute,
      &exec,
      &self.provider,
      probe,
      &self.cancel,
    )?;

    let (run, said) = match outcome {
      Outcome::Hit(run) => (run, StageOutcome::Hit),
      Outcome::Finished(run) if resumed => (run, StageOutcome::Resumed),
      Outcome::Finished(run) => (run, StageOutcome::Computed),
      other => {
        let reason = other
          .refusal(&key)
          .unwrap_or_else(|| "stopped before its end; run the same cell again to continue".to_owned());

        return Err(NbError::Run {
          run: spec.name(),
          reason,
        });
      }
    };

    stage.close(said)?;
    println!(
      "{} {} ({}) in {:.2} s",
      said.word(),
      spec.name(),
      short(&hex),
      started.elapsed().as_secs_f64()
    );

    Ok(run)
  }

  /// The held-out evaluation of `run`, done once: a store that holds the report answers at once.
  ///
  /// # Errors
  ///
  /// The errors of embedding and scoring; a dataset that is not pinned in this store.
  pub fn evaluate(&self, run: &FinishedRun) -> NbResult<Report> {
    self.runtime()?;

    let hex = run.key().to_hex();
    let stage = Stage::open_in(self.env.session.as_deref(), "evaluate", &[("run", &hex)])?;
    let report = the::train::evaluate(&self.store, run, &self.compute, &self.cancel)?;

    let said = match report.outcome() {
      the::store::Outcome::Hit | the::store::Outcome::Fetched => StageOutcome::Hit,
      the::store::Outcome::Created | the::store::Outcome::Raced => StageOutcome::Computed,
    };

    stage.close(said)?;

    Ok(report)
  }

  // A run the store already held may have trained in another session, on another device than this context's: the
  // record is the one place that knows.
  /// The device `run` trained on (`metal:0`, `flex:0`), as the system's own summary of the run names it.
  ///
  /// # Errors
  ///
  /// The errors of reading the run's summary, and [`NbError::Run`] for a run whose record names no device.
  pub fn trained_on(&self, run: &FinishedRun) -> NbResult<String> {
    the::runs::list::summary(&self.store, &run.key())?
      .map(|summary| summary.device)
      .filter(|device| !device.is_empty())
      .ok_or_else(|| NbError::Run {
        run: short(&run.key().to_hex()).to_owned(),
        reason: "its record names no device".to_owned(),
      })
  }

  /// `run`'s identity as the rows of a frame name it, read from its record.
  #[must_use]
  pub fn label(&self, run: &FinishedRun, spec: &RunSpec) -> RunLabel {
    RunLabel {
      run: short(&run.key().to_hex()).to_owned(),
      name: spec.name(),
      arm: spec.arm.clone(),
      seed: spec.seed,
      held_out: spec.held_out.clone(),
      scratch: spec.scratch,
      fixture: self.env.fixture,
    }
  }

  /// The run's training scalars as a long frame: `u` (update), `name`, `value`.
  ///
  /// # Errors
  ///
  /// The errors of reading the run's events, and a polars error.
  pub fn scalars(&self, run: &FinishedRun) -> NbResult<DataFrame> {
    let reader = RunReader::open(&self.store, &run.key(), NUMERICS_EPOCH)?;
    let (mut u, mut name, mut value) = (Vec::new(), Vec::new(), Vec::new());

    for line in reader.lines() {
      if let the::runs::event::Event::Scalars { v, .. } = &line.line.event {
        for (scalar, x) in v {
          u.push(line.line.u);
          name.push(scalar.to_string());
          value.push(*x);
        }
      }
    }

    frame(vec![
      Series::new("u".into(), u).into(),
      Series::new("name".into(), name).into(),
      Series::new("value".into(), value).into(),
    ])
  }
}

/// A report's cards as frames' rows, every gallery of it under `run`.
#[must_use]
pub fn report_rows(report: &Report, run: &RunLabel) -> CardRows {
  let mut rows = CardRows::new();

  for (label, (_, card)) in &report.report().cards {
    rows.push(run, label, card);
  }

  rows
}

/// Every card of `report` as Verdict prints it: each metric with its interval, chance, p-value, basis and floors,
/// then the floors that could not be computed and the text encoder's parity.
#[must_use]
pub fn report_text(report: &Report) -> String {
  let verdict = report.report();
  let mut text = String::new();

  // Writing into a `String` cannot fail; the results of `writeln!` below are dropped for that reason.
  for (label, (_, card)) in &verdict.cards {
    let _ = writeln!(text, "[{label}]\n{card}");
  }

  for missing in &verdict.notes.floors_missing {
    let _ = writeln!(text, "floor not computed: {missing}");
  }

  let encoder = &verdict.notes.parity;

  match encoder.get("name").and_then(Value::as_str) {
    Some(name) => {
      let revision = encoder.get("revision").and_then(Value::as_str).unwrap_or("unknown");
      let _ = writeln!(
        text,
        "text encoder: {name} at {}, parity: {}",
        short(revision),
        Parity::of_report(report).word()
      );
    }
    None => text.push_str("text encoder: none\n"),
  }

  text
}
