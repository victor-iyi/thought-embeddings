//! [`Plan::read`]: a published plan as a worker is given it, from the store or its tier by key; and its pin in a store
//! that did not plan it.

use the_store::{Key, Store};

use super::MatrixError;
use crate::catalog::ProtocolName;
use crate::error::TrainError;
use crate::keys::RunSpec;
use crate::plan::{Plan, PlannedRun};

impl Plan {
  /// The plan published under `key`, read from `store` or its tier: what a worker on any machine works from. It is
  /// never planned again, so every machine names the plan's runs by the keys the planner computed.
  ///
  /// # Errors
  ///
  /// The errors of reading the plan, and [`MatrixError::Plan`] for a run whose spec does not read.
  pub fn read(store: &Store, key: &Key) -> Result<Self, TrainError> {
    let file = the_runs::plan::read(store, key)?;

    let runs = file
      .runs
      .into_iter()
      .map(|run| {
        let spec: RunSpec = serde_json::from_value(run.spec).map_err(|error| MatrixError::Plan {
          key: *key,
          reason: format!("the spec of run {}: {error}", run.name),
        })?;

        Ok(PlannedRun {
          name: run.name,
          key: run.key,
          bill: run.bill,
          spec,
        })
      })
      .collect::<Result<Vec<_>, TrainError>>()?;

    // Each run's spec names its protocol typed already, so a plan whose own name for it is not one is corrupt.
    let protocol = ProtocolName::from_name(&file.protocol).ok_or_else(|| MatrixError::Plan {
      key: *key,
      reason: format!("unknown protocol `{}`", file.protocol),
    })?;

    Ok(Self {
      experiment: file.experiment,
      dataset: file.dataset,
      protocol,
      index: file.index,
      runs,
      key: *key,
      missing: Vec::new(),
    })
  }
}

/// Pins `plan` in `store` under the name its planner pins it with, so this store's listing shows it and a collection
/// keeps its bills: a machine that only works a plan holds it as the planner does.
///
/// # Errors
///
/// The store's errors.
pub(super) fn pin(store: &Store, plan: &Plan) -> Result<(), TrainError> {
  let name = the_runs::plan::pin_name(&plan.experiment, &plan.dataset, plan.protocol.name());

  Ok(store.pin(&name, &plan.key)?)
}
