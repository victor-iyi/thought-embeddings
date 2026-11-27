//! Plans: plan an experiment, and a plan as a frame.

use std::collections::BTreeMap;

use polars::prelude::{DataFrame, NamedFrom, Series};
use rayon::prelude::*;
use the::runs::plan::pin_name;
use the::store::Key;
use the::train::{Plan, PlanOptions};

use crate::context::Context;
use crate::error::NbResult;
use crate::frames::{frame, short};
use crate::stages::{Stage, StageOutcome};

impl Context {
  // The planner does not say whether it found the plan. The stage counts it a hit only when this store already
  // pinned the very plan it returns (the same key under the same pin), which means its inputs were built here
  // before; anything else, a plan fetched from the tier included, is counted as computed rather than hidden.
  /// Plans `experiment` on `dataset`, every protocol, arm, fold and seed: nothing trains, every run's inputs are built
  /// or found. A stage of the session: `hit` when this store already pinned the same plan, else `computed`.
  ///
  /// # Errors
  ///
  /// The planner's errors: an unknown experiment, a dataset that is not built or lacks a requirement.
  pub fn plan(&self, experiment: &str, dataset: &str) -> NbResult<Plan> {
    self.runtime()?;

    let before = self
      .catalog
      .experiment(experiment)?
      .protocols
      .iter()
      .cloned()
      .map(|protocol| {
        let pinned = self.store.pinned(&pin_name(experiment, dataset, &protocol))?;

        Ok((protocol, pinned))
      })
      .collect::<NbResult<BTreeMap<String, Option<Key>>>>()?;
    let mut stage = Stage::open_in(
      self.env.session.as_deref(),
      "plan",
      &[("experiment", experiment), ("dataset", dataset)],
    )?;
    let plan = the::train::plan(
      &self.store,
      &self.catalog,
      experiment,
      dataset,
      &PlanOptions::default(),
      &self.provider,
      &self.cancel,
    )?;

    let said = if before.get(plan.protocol.name()) == Some(&Some(plan.key)) {
      StageOutcome::Hit
    } else {
      StageOutcome::Computed
    };

    stage.label("plan", &plan.key.to_hex());
    stage.close(said)?;

    Ok(plan)
  }

  /// The plan as a frame: `key` (16 digits), `name`, `arm`, `held_out`, `seed`, `finished` (this store or its tier
  /// holds the record).
  ///
  /// # Errors
  ///
  /// The store's errors while looking runs up, and a polars error.
  pub fn plan_frame(&self, plan: &Plan) -> NbResult<DataFrame> {
    // One record lookup per run, on all cores; collected in plan order.
    let finished = plan
      .runs
      .par_iter()
      .map(|run| Ok(the::train::find_finished(&self.store, &run.key)?.is_some()))
      .collect::<NbResult<Vec<bool>>>()?;
    let runs = &plan.runs;

    frame(vec![
      Series::new(
        "key".into(),
        runs
          .iter()
          .map(|r| short(&r.key.to_hex()).to_owned())
          .collect::<Vec<_>>(),
      )
      .into(),
      Series::new("name".into(), runs.iter().map(|r| r.name.clone()).collect::<Vec<_>>()).into(),
      Series::new(
        "arm".into(),
        runs.iter().map(|r| r.spec.arm.clone()).collect::<Vec<_>>(),
      )
      .into(),
      Series::new(
        "held_out".into(),
        runs.iter().map(|r| r.spec.held_out.clone()).collect::<Vec<_>>(),
      )
      .into(),
      Series::new("seed".into(), runs.iter().map(|r| r.spec.seed).collect::<Vec<_>>()).into(),
      Series::new("finished".into(), finished).into(),
    ])
  }
}
