//! Plans: one experiment on one dataset under one protocol, expanded into `arms x folds x seeds` runs, each with its
//! spec, key and bill, and the key of the dataset's index, published as `train.plan`.
//!
//! The plan holds everything a worker on another machine needs. Every run's inputs are built (or found) while it is
//! planned, so its key and bill are known before anything trains; runs share those inputs through their keys.

use std::collections::BTreeSet;

use the_compute::NUMERICS_EPOCH;
use the_ir::Requirement;
use the_runs::artifacts::publish_inputs;
use the_runs::plan::{PLAN_SCHEMA, PlanFile, publish};
use the_store::{Cancel, Key, Store};
use the_verdict::artifacts::text::{TextHandle, TextLevel, TextProvider};
use the_view::View;

use crate::catalog::{Catalog, FoldNames, PlanOptions, Protocol, ProtocolName};
use crate::contrastive::{Text, prepare};
use crate::error::TrainError;
use crate::keys::{InputRole, RunSpec};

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

/// What decides a run's text targets: its dataset, its tasks, its text encoder and the level of text it embeds.
type TextAsk = (String, Vec<String>, String, TextLevel);

/// Plans `experiment` on `dataset`: checks that the dataset meets what the experiment and its protocol need, builds
/// (or finds) every run's inputs, computes every run key, and publishes `train.plan`.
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
  let specs = catalog.specs(experiment, dataset, &folds, options)?;

  // In order, one run after another: runs share their views, fits and text targets through keys, so the first run
  // builds what the others then find; running them at once would only wait on the same artifacts' locks.
  let mut runs = Vec::with_capacity(specs.len());
  let mut texts = Vec::new();
  // Every run of one dataset, task set and text encoder reads the same targets: the provider resolves them once (a
  // resolve may open a device and look the targets up in the store), and each later run checks the store's copy
  // against that handle. The list holds one entry per distinct ask, a handful at most.
  let mut handles: Vec<(TextAsk, TextHandle)> = Vec::new();

  for spec in specs {
    cancel.check().map_err(|_| TrainError::Cancelled)?;

    let ask = (
      spec.dataset.clone(),
      spec.tasks.clone(),
      spec.recipe.text.model().to_owned(),
      spec.recipe.text_level(),
    );
    let known = handles
      .iter()
      .find(|(held, _)| *held == ask)
      .map(|(_, handle)| handle.clone());
    let inputs = if let Some(handle) = &known {
      prepare(store, &spec, Text::Handle(handle), cancel)?
    } else {
      let inputs = prepare(store, &spec, Text::Provider(provider), cancel)?;
      handles.push((ask, inputs.text.clone()));

      inputs
    };
    let (bill, _) = publish_inputs(&store.without_tier(), &inputs.bill.lines())?;

    texts.extend(
      inputs
        .bill
        .reads
        .iter()
        .filter(|line| line.role == InputRole::Text)
        .map(|line| line.key),
    );
    runs.push((
      PlannedRun {
        name: spec.name(),
        key: inputs.key,
        bill: bill.manifest.key,
        spec,
      },
      inputs.bill.reads.iter().map(|line| line.key).collect::<Vec<Key>>(),
    ));
  }

  let file = PlanFile {
    schema: PLAN_SCHEMA.to_owned(),
    experiment: experiment.to_owned(),
    dataset: dataset.to_owned(),
    protocol: protocol.name.name().to_owned(),
    epoch: NUMERICS_EPOCH.to_owned(),
    index: view.key(),
    runs: runs
      .iter()
      .map(|(run, _)| {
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
    remote(store, artifact.key(), view.key(), &runs, &texts, options.push_inputs)?
  } else {
    Vec::new()
  };

  Ok(Plan {
    experiment: experiment.to_owned(),
    dataset: dataset.to_owned(),
    protocol: protocol.name,
    index: view.key(),
    runs: runs.into_iter().map(|(run, _)| run).collect(),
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

/// Pushes the plan and its bills to the store's tier, and lists the inputs the tier lacks with their sizes, uploading
/// them when `push_inputs` is set. The dataset's index `index` is one of them: a worker on another machine opens the
/// dataset by it. So are the artifacts the text targets `texts` are keyed on by content ([`keyed_on`]).
///
/// # Errors
///
/// The store's errors.
fn remote(
  store: &Store,
  plan: Key,
  index: Key,
  runs: &[(PlannedRun, Vec<Key>)],
  texts: &[Key],
  push_inputs: bool,
) -> Result<Vec<(Key, u64)>, TrainError> {
  store.push_one(&plan)?;

  for (run, _) in runs {
    store.push_one(&run.bill)?;
  }

  let mut inputs: Vec<Key> = runs.iter().flat_map(|(_, inputs)| inputs.iter().copied()).collect();
  inputs.push(index);
  inputs.extend(keyed_on(store, texts)?);
  inputs.sort_unstable();
  inputs.dedup();

  let mut missing = Vec::new();

  // One manifest look per input on the tier, in key order: a plan names a few dozen.
  for key in inputs {
    if store.tier_manifest(&key)?.is_some() {
      continue;
    }

    let bytes = store.manifest(&key)?.map_or(0, |manifest| manifest.total_bytes());

    if push_inputs {
      store.push_one(&key)?;
    }

    missing.push((key, bytes));
  }

  Ok(missing)
}

// A text provider keys its targets on the content of the token ids they were computed from, so a worker that is to
// find the targets on the tier must find those ids there too; with both at hand it never needs the encoder's files.
// The model's files are named by key, not by content, so they are never among these.
/// The local artifacts the recipes of `texts` name by their content rather than by their key: the token ids the text
/// targets were computed from.
///
/// One pass over the local manifests, made only when there are text targets.
///
/// # Errors
///
/// The store's errors.
fn keyed_on(store: &Store, texts: &[Key]) -> Result<Vec<Key>, TrainError> {
  let local = store.without_tier();
  let mut contents = BTreeSet::new();

  for key in texts {
    if let Some(manifest) = local.manifest(key)? {
      contents.extend(manifest.recipe.inputs.iter().copied());
    }
  }

  if contents.is_empty() {
    return Ok(Vec::new());
  }

  let (manifests, _) = local.scan()?;

  Ok(
    manifests
      .into_iter()
      .filter(|manifest| contents.contains(&manifest.output) && !contents.contains(&manifest.key))
      .map(|manifest| manifest.key)
      .collect(),
  )
}
