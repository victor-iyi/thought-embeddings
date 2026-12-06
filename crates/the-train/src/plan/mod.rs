//! Plans: one experiment on one dataset under one protocol, expanded into `arms x folds x seeds` runs, each with its
//! spec, key and bill, and the key of the dataset's index, published as `train.plan`.
//!
//! The plan holds everything a worker on another machine needs. Every run's inputs are built (or found) while it is
//! planned, so its key and bill are known before anything trains; the runs of one fold share those inputs, which are
//! prepared once for all of them.

mod prime;
mod remote;

use the_compute::NUMERICS_EPOCH;
use the_ir::Requirement;
use the_runs::plan::{PLAN_SCHEMA, PlanFile, publish};
use the_store::{Cancel, Key, Store};
use the_verdict::artifacts::text::TextProvider;
use the_view::View;

use crate::catalog::{Arm, Catalog, FoldNames, PlanOptions, Protocol, ProtocolName};
use crate::error::TrainError;
use crate::keys::{InputRole, RunSpec};
use prime::{Primed, primed};
use remote::remote;

#[cfg(all(test, feature = "testing"))]
mod tests;

/// The errors of the `plan` module.
///
/// # Examples
///
/// ```
/// use the_train::plan::PlanError;
///
/// let error = PlanError::Unmet {
///   experiment: "align".into(),
///   dataset: "demo".into(),
///   unmet: vec!["gaze".into(), "words".into()],
/// };
///
/// assert_eq!(error.to_string(), "dataset demo lacks gaze, words, which experiment align needs");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum PlanError {
  /// The dataset lacks what the experiment or the protocol needs.
  #[error("dataset {dataset} lacks {}, which experiment {experiment} needs", .unmet.join(", "))]
  Unmet {
    /// The experiment.
    experiment: String,
    /// The dataset.
    dataset: String,
    /// The requirements it does not meet.
    unmet: Vec<String>,
  },

  /// The experiment is scored under several protocols and the options name none, or one it does not list.
  #[error("cannot pick a protocol for experiment {experiment}: {reason}")]
  Protocol {
    /// The experiment.
    experiment: String,
    /// What is wrong.
    reason: String,
  },
}

/// One experiment on one dataset under one protocol, expanded into runs.
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
  /// The experiment.
  pub experiment: String,
  /// The dataset.
  pub dataset: String,
  /// The protocol.
  pub protocol: ProtocolName,
  /// The key of the dataset's index.
  pub index: Key,
  /// The runs, in plan order: arms, then folds, then seeds.
  pub runs: Vec<PlannedRun>,
  /// The `train.plan` artifact's key, pinned as `plan.<experiment>.<dataset>.<protocol>`.
  pub key: Key,
  /// With [`PlanOptions::remote`]: the inputs the tier lacked, each with its size in bytes; uploaded when
  /// [`PlanOptions::push_inputs`] was set.
  pub missing: Vec<(Key, u64)>,
}

/// One run of a plan.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedRun {
  /// Its name: `experiment/arm/dataset/protocol/held-out/seed`.
  pub name: String,
  /// Its key: the key of its record once it is finished.
  pub key: Key,
  /// Its published bill of inputs.
  pub bill: Key,
  /// Its spec, as [`run`](crate::contrastive::run) takes it.
  pub spec: RunSpec,
}

/// Plans `experiment` on `dataset`: checks that the dataset meets what the experiment and its protocol need, builds
/// (or finds) every run's inputs, computes every run key, and publishes `train.plan`.
///
/// The runs of one fold (its arms that read the same view, fit and text, and every seed) share one preparation of
/// their inputs, and the folds are prepared side by side: the plan is the same as one made run by run.
///
/// With [`PlanOptions::remote`], the plan and the bills are pushed to the store's tier and the inputs the tier lacks
/// are listed with their sizes; [`PlanOptions::push_inputs`] uploads them.
///
/// # Errors
///
/// [`PlanError::Unmet`] for a dataset that lacks a requirement, [`PlanError::Protocol`] for a protocol that is not
/// the experiment's, the catalogue's errors for an unknown arm, fold or seed, and the errors of preparing the runs'
/// inputs and of the store.
///
/// # Examples
///
/// ```no_run
/// use the_store::{Cancel, Store};
/// use the_train::catalog::{Catalog, PlanOptions};
/// use the_verdict::artifacts::text::TextProvider;
///
/// /// Prints every run of the demo plan with its key.
/// fn show(store: &Store, provider: &dyn TextProvider) -> Result<(), the_train::error::TrainError> {
///   let options = PlanOptions::default();
///   let plan = the_train::plan(store, &Catalog::find()?, "demo", "demo", &options, provider, &Cancel::new())?;
///
///   for run in &plan.runs {
///     println!("{} {}", run.name, run.key);
///   }
///
///   Ok(())
/// }
/// ```
pub fn plan(
  store: &Store,
  catalog: &Catalog,
  experiment: &str,
  dataset: &str,
  options: &PlanOptions,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<Plan, TrainError> {
  let entry = catalog.experiment(experiment)?;
  let protocol = protocol_of(catalog, experiment, &entry.protocols, options)?;

  let mut tasks = entry.tasks.get(dataset).cloned().unwrap_or_default();
  tasks.sort();
  tasks.dedup();

  let names: Vec<&str> = tasks.iter().map(String::as_str).collect();
  let view = View::open(store, dataset)?.tasks(&names)?;

  check_requirements(
    &view,
    experiment,
    dataset,
    entry.requires.iter().chain(&protocol.requires),
  )?;

  let recipe = catalog.recipe(experiment, None)?;
  let folds: Vec<FoldNames> = view
    .splits(&protocol.split(&recipe)?)?
    .folds()
    .iter()
    .map(FoldNames::from)
    .collect();
  let options = runnable_arms(&view, experiment, dataset, &entry.arms, options)?;
  let specs = catalog.specs(experiment, dataset, &folds, &options)?;

  let prepared = primed(store, &specs, provider, cancel)?;
  let runs: Vec<PlannedRun> = specs
    .into_iter()
    .zip(prepared.specs)
    .map(|(spec, Primed { published, key })| PlannedRun {
      name: spec.name(),
      key,
      bill: published,
      spec,
    })
    .collect();

  let file = PlanFile {
    schema: PLAN_SCHEMA.to_owned(),
    experiment: experiment.to_owned(),
    dataset: dataset.to_owned(),
    protocol: protocol.name.name().to_owned(),
    epoch: NUMERICS_EPOCH.to_owned(),
    index: view.key(),
    runs: runs
      .iter()
      .map(|run| {
        Ok(the_runs::plan::PlannedRun {
          name: run.name.clone(),
          key: run.key,
          bill: run.bill,
          arm: run.spec.arm.clone(),
          seed: run.spec.seed,
          held_out: run.spec.held_out.clone(),
          spec: serde_json::to_value(&run.spec).map_err(the_runs::RunsError::Encode)?,
        })
      })
      .collect::<Result<_, TrainError>>()?,
  };
  let (artifact, _) = publish(&store.without_tier(), &file)?;

  let missing = if options.remote && store.has_remote() {
    // Every fold's reads once: the inputs the tier must hold, and the text targets among them.
    let reads = prepared.folds.iter().flat_map(|fold| &fold.bill.reads);
    let texts: Vec<Key> = reads
      .clone()
      .filter(|line| line.role == InputRole::Text)
      .map(|line| line.key)
      .collect();

    remote(
      store,
      (artifact.key(), view.key()),
      runs.iter().map(|run| run.bill),
      (reads.map(|line| line.key).collect(), &texts),
      (options.push_inputs, cancel),
    )?
  } else {
    Vec::new()
  };

  Ok(Plan {
    experiment: experiment.to_owned(),
    dataset: dataset.to_owned(),
    protocol: protocol.name,
    index: view.key(),
    runs,
    key: artifact.key(),
    missing,
  })
}

/// The protocol a plan of `experiment` runs under: the one `options` names, or the experiment's only one.
///
/// # Errors
///
/// [`PlanError::Protocol`] when the options name a protocol the experiment is not scored under, or none while it
/// lists several; the catalogue's error for an unknown protocol.
fn protocol_of<'a>(
  catalog: &'a Catalog,
  experiment: &str,
  protocols: &[String],
  options: &PlanOptions,
) -> Result<&'a Protocol, TrainError> {
  let fail = |reason: String| PlanError::Protocol {
    experiment: experiment.to_owned(),
    reason,
  };

  match (&options.protocol, protocols) {
    (Some(name), _) if protocols.contains(name) => catalog.protocol(name),
    (Some(name), _) => Err(fail(format!("is not scored under {name}")).into()),
    (None, [only]) => catalog.protocol(only),
    (None, _) => Err(fail("is scored under several protocols: name one".to_owned()).into()),
  }
}

/// `options` narrowed to the arms the dataset runs: an arm whose own requirements the dataset lacks is planned out
/// when no arm is named, and refused when it is.
///
/// # Errors
///
/// [`PlanError::Unmet`] for a named arm the dataset cannot run.
fn runnable_arms(
  view: &View,
  experiment: &str,
  dataset: &str,
  arms: &[Arm],
  options: &PlanOptions,
) -> Result<PlanOptions, TrainError> {
  let capabilities = &view.dataset().index().capabilities;

  let names: Vec<String> = match &options.arms {
    None => arms
      .iter()
      .filter(|arm| arm.runs_on(capabilities))
      .map(|arm| arm.name.clone())
      .collect(),
    Some(names) => {
      if let Some(arm) = arms
        .iter()
        .find(|arm| names.contains(&arm.name) && !arm.runs_on(capabilities))
      {
        check_requirements(
          view,
          &format!("{experiment}, arm {}", arm.name),
          dataset,
          arm.requires.iter(),
        )?;
      }

      names.clone()
    }
  };

  Ok(PlanOptions {
    arms: Some(names),
    ..options.clone()
  })
}

/// Checks `requires` against the dataset's own index.
///
/// # Errors
///
/// [`PlanError::Unmet`] naming every one the dataset does not meet.
fn check_requirements<'a>(
  view: &View,
  experiment: &str,
  dataset: &str,
  requires: impl Iterator<Item = &'a Requirement>,
) -> Result<(), TrainError> {
  let capabilities = &view.dataset().index().capabilities;
  let unmet: Vec<String> = requires
    .filter(|requirement| !requirement.met_by(capabilities))
    .map(ToString::to_string)
    .collect();

  if unmet.is_empty() {
    return Ok(());
  }

  Err(
    PlanError::Unmet {
      experiment: experiment.to_owned(),
      dataset: dataset.to_owned(),
      unmet,
    }
    .into(),
  )
}
