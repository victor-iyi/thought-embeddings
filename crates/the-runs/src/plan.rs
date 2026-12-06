//! Plans: one experiment on one dataset under one protocol, expanded into runs and published as `train.plan`, the
//! only source of run keys for a worker on another machine; and read back as cells with no tensor library.
//!
//! ```text
//! train.plan/
//!   plan.json   the experiment, dataset, protocol, numerics epoch, the dataset's index key, and every run's name,
//!               key, bill, arm, seed, held-out subject and spec
//! ```
//!
//! The plan's recipe inputs are the bills, so its pin keeps the inputs of every run of the matrix.

use serde::{Deserialize, Serialize};
use the_store::{Artifact, Determinism, Key, Outcome, Recipe, Store, StoreError, write_file};

use crate::artifacts::{produce, read_json, report_recipe, run_producer};
use crate::error::{RunsError, json};
use crate::pins::{PLAN_PREFIX, Pin};

/// A plan's kind.
pub const PLAN_KIND: &str = "train.plan";

/// The version of a plan's producer.
pub const PLAN_VERSION: u32 = 1;

/// The plan's file inside a `train.plan` artifact.
pub const PLAN_JSON: &str = "plan.json";

/// The schema of `plan.json`.
pub const PLAN_SCHEMA: &str = "the.plan/1";

/// `plan.json`: everything a worker on another machine needs to run the plan's runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanFile {
  /// [`PLAN_SCHEMA`].
  pub schema: String,
  /// The experiment.
  pub experiment: String,
  /// The dataset it is measured on.
  pub dataset: String,
  /// The protocol.
  pub protocol: String,
  /// The numerics epoch every run is keyed by.
  pub epoch: String,
  /// The key of the dataset's index, which a worker opens with no locally built dataset.
  pub index: Key,
  /// The runs, in plan order.
  pub runs: Vec<PlannedRun>,
}

/// One run of a plan.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlannedRun {
  /// Its name (`experiment/arm/dataset/protocol/held-out/seed`).
  pub name: String,
  /// Its key.
  pub key: Key,
  /// Its bill of inputs.
  pub bill: Key,
  /// The arm.
  pub arm: String,
  /// The seed.
  pub seed: u64,
  /// The held-out subject.
  pub held_out: String,
  /// The run's spec, as the planner wrote it.
  pub spec: serde_json::Value,
}

/// One cell of a plan: a run, where it sits in the matrix, and its report when there is one.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Cell {
  /// The arm.
  pub arm: String,
  /// The seed.
  pub seed: u64,
  /// The held-out subject.
  pub held_out: String,
  /// The run's key.
  pub run: Key,
  /// Its held-out report, when this store or its tier holds one.
  pub report: Option<Key>,
}

/// The parameters of a plan's recipe: what it expands and the keys it computed.
#[derive(Serialize)]
struct PlanParams<'a> {
  /// The experiment.
  experiment: &'a str,
  /// The dataset.
  dataset: &'a str,
  /// The protocol.
  protocol: &'a str,
  /// The dataset's index.
  index: Key,
  /// Every run's key, in plan order.
  runs: Vec<Key>,
}

/// The recipe of `plan`: its runs' bills are its inputs, in plan order.
///
/// # Errors
///
/// [`StoreError::Params`] if the parameters do not serialise.
pub fn plan_recipe(plan: &PlanFile) -> Result<Recipe, StoreError> {
  let params = PlanParams {
    experiment: &plan.experiment,
    dataset: &plan.dataset,
    protocol: &plan.protocol,
    index: plan.index,
    runs: plan.runs.iter().map(|run| run.key).collect(),
  };

  Ok(
    Recipe::new(PLAN_KIND, run_producer("plan", PLAN_VERSION, &plan.epoch))
      .params(&params)?
      .inputs(plan.runs.iter().map(|run| run.bill)),
  )
}

/// The pin of a plan: `plan.<experiment>.<dataset>.<protocol>`.
#[must_use]
pub fn pin_name(experiment: &str, dataset: &str, protocol: &str) -> String {
  format!("{PLAN_PREFIX}{experiment}.{dataset}.{protocol}")
}

/// Publishes `plan` and pins it as [`pin_name`]. The first published copy wins, so two planners agree on one plan.
///
/// # Errors
///
/// The store's errors, and [`RunsError::Json`] if the plan does not serialise.
pub fn publish(store: &Store, plan: &PlanFile) -> Result<(Artifact, Outcome), RunsError> {
  let recipe = plan_recipe(plan)?;
  let bytes = serde_json::to_vec_pretty(plan).map_err(json(PLAN_JSON))?;

  let made = produce(store, &recipe, Determinism::Recipe, move |dir| {
    Ok(vec![write_file(dir, PLAN_JSON, &bytes)?])
  })?;

  store.pin(
    &pin_name(&plan.experiment, &plan.dataset, &plan.protocol),
    &recipe.key(),
  )?;

  Ok(made)
}

/// Reads the plan `plan` from the store or its tier.
///
/// # Errors
///
/// [`RunsError::Malformed`] when no such plan is held, or it is not a plan; the store's errors; and
/// [`RunsError::Io`] or [`RunsError::Json`] when `plan.json` does not read.
pub fn read(store: &Store, plan: &Key) -> Result<PlanFile, RunsError> {
  let malformed = |reason: &str| RunsError::Malformed {
    key: *plan,
    kind: PLAN_KIND,
    reason: reason.to_owned(),
  };

  let artifact = store
    .get(plan)?
    .ok_or_else(|| malformed("neither this store nor its tier holds it"))?;

  if artifact.manifest.recipe.kind != PLAN_KIND {
    return Err(malformed(&format!("its kind is {}", artifact.manifest.recipe.kind)));
  }

  read_json(&artifact, PLAN_JSON)
}

/// A published plan as cells of (arm, seed, held-out subject, run key, report), in plan order. Walks no chain.
///
/// A run's report is the one its `run.<id>.report` pin names, else the one its report recipe keys when this store
/// or its tier holds it.
///
/// # Errors
///
/// The errors of [`read`], and the store's errors.
pub fn cells(store: &Store, plan: &Key) -> Result<Vec<Cell>, RunsError> {
  let file = read(store, plan)?;
  let mut cells = Vec::with_capacity(file.runs.len());

  // In plan order, one pin and at most one manifest read per run: a plan is tens of runs.
  for run in file.runs {
    let report = if let Some(report) = store.pinned(&Pin::Report.name(&run.key))? {
      Some(report)
    } else {
      let key = report_recipe(&run.key, &file.epoch)?.key();
      store.manifest(&key)?.map(|_| key)
    };

    cells.push(Cell {
      arm: run.arm,
      seed: run.seed,
      held_out: run.held_out,
      run: run.key,
      report,
    });
  }

  Ok(cells)
}
