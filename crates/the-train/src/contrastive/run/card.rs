//! What a run's card says of it: its identity before anything exists, and what its held-out evaluation and a
//! restart read back from a record's or a state's card.

use std::collections::BTreeMap;

use serde_json::{Value, json};
use the_compute::{Compute, NUMERICS_EPOCH};
use the_runs::AttemptId;
use the_runs::artifacts::{CARD, read_json, run_recipe};
use the_runs::event::{Fold, Host, Open, SCHEMA};
use the_runs::live::host_name;
use the_store::Key;
use the_verdict::MetricName;
use the_verdict::artifacts::text::TextHandle;

use super::super::ContrastiveError;
use super::super::inputs::Inputs;
use crate::error::TrainError;
use crate::keys::{InputLine, RunSpec};
use crate::lifecycle::{FinishedRun, RunIdentity, SelectionRule, Unit};
use crate::recipe::Exec;

/// Who and what the run is, before anything exists: its keyed recipe, its bill, its `open` line and its card.
///
/// The card carries the spec (its `[exec]` the one the run was started with) and the bill, so a finished run's record
/// says what to rebuild for its held-out evaluation, and on which device.
///
/// # Errors
///
/// The store's error for a parameter that is not finite, and [`ContrastiveError::Read`] for a spec that does not
/// serialise.
pub(super) fn identity(inputs: &Inputs, bill: Key, compute: &Compute, exec: &Exec) -> Result<RunIdentity, TrainError> {
  let spec = &inputs.spec;
  let named: Vec<Key> = inputs.bill.reads.iter().map(InputLine::named_by).collect();
  let recipe = run_recipe(&spec.params(&inputs.bill), &named, NUMERICS_EPOCH)?;
  let key = recipe.key();

  let fold = inputs
    .splits
    .folds()
    .iter()
    .find(|fold| fold.held_out == spec.held_out)
    .map_or_default(|fold| Fold {
      held_out: vec![fold.held_out.clone()],
      validation: fold.validation.clone(),
      train: fold.train.clone(),
    });

  let build = json!({ "numerics": NUMERICS_EPOCH, "version": env!("CARGO_PKG_VERSION") });
  let device = serde_json::to_value(compute.identity()).unwrap_or(Value::Null);
  // `[exec]` never moves the key, so the card records the one the run was started with, not the recipe file's.
  let mut started = spec.clone();
  started.recipe.exec = exec.clone();
  let spec_value = serde_json::to_value(&started).map_err(|error| ContrastiveError::Read(error.to_string()))?;
  let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

  let open = Open {
    schema: SCHEMA.to_owned(),
    run: key,
    attempt: 0,
    id: AttemptId::from_bytes([0; 8]),
    name: spec.name(),
    experiment: spec.experiment.clone(),
    arm: spec.arm.clone(),
    scratch: spec.scratch,
    dataset: spec.dataset.clone(),
    tasks: spec.tasks.clone(),
    protocol: spec.protocol.name.name().to_owned(),
    seed: spec.seed,
    fold: fold.clone(),
    recipe: spec.recipe.keyed(),
    exec: serde_json::to_value(exec).unwrap_or(Value::Null),
    inputs: bill,
    unit: Unit::Update.name().to_owned(),
    total: None,
    build: build.clone(),
    host: Host {
      name: host_name().to_owned(),
      os: std::env::consts::OS.to_owned(),
      cores: u32::try_from(cores).unwrap_or(u32::MAX),
      memory_bytes: 0,
    },
    device: device.clone(),
    numerics: json!({
      "precision": spec.recipe.precision,
      "masks": exec.masks.on(compute.identity().id.backend),
      "feed": exec.feed,
    }),
    text: inputs.text.card.clone(),
    refused: BTreeMap::new(),
    pid: 0,
  };

  let card = json!({
    "name": spec.name(),
    "experiment": spec.experiment,
    "arm": spec.arm,
    "dataset": spec.dataset,
    "scratch": spec.scratch,
    "seed": spec.seed,
    "fold": fold,
    "build": build,
    "device": device,
    "text": inputs.text.card,
    "spec": spec_value,
    "bill": bill,
    "fit": fit_card(inputs),
    "batch": batch_card(spec),
    "targets": Targets {
      key: inputs.text.targets,
      vectors: inputs.text.vectors,
      dim: inputs.text.dim,
      pieces: inputs.text.pieces,
      spec: inputs.text.spec.clone(),
    },
  });

  Ok(RunIdentity {
    recipe,
    bill,
    open,
    card,
    epoch: NUMERICS_EPOCH,
    selection: SelectionRule {
      metric: spec
        .recipe
        .select
        .balanced_k()
        .map_or(MetricName::RankPercentile, MetricName::BalancedTop),
      patience: spec.recipe.budget.patience,
    },
  })
}

/// What the fit made, not only what the recipe asked: a per-subject z-score falls back to the pooled one where a
/// subject has no training rows, and the clamp is recorded beside it; null for no fit.
fn fit_card(inputs: &Inputs) -> Value {
  inputs.fitted.as_ref().map_or(Value::Null, |fitted| {
    json!({
      "fit": fitted.report().fit,
      "clamp": fitted.clamp(),
    })
  })
}

/// What `sampler.batch` counts: readings, or for word readings sentences, every word slot of which is an anchor; each
/// step records its anchors under the scalar named here.
fn batch_card(spec: &RunSpec) -> Value {
  json!({
    "size": spec.recipe.sampler.batch(),
    "counts": if spec.recipe.view.unit().is_word() { "sentences" } else { "readings" },
    "anchors": crate::optim::ring::BATCH_ANCHORS,
  })
}

/// The field `name` of `artifact`'s card, read as a `T`; `key` names the run in the refusal.
///
/// # Errors
///
/// [`ContrastiveError::Record`] when the card lacks the field or it does not read, and the errors of reading the card.
pub(crate) fn card_field<T: serde::de::DeserializeOwned>(
  card: &Value,
  key: Key,
  name: &str,
) -> Result<T, ContrastiveError> {
  let value = card.get(name).cloned().ok_or_else(|| ContrastiveError::Record {
    key,
    reason: format!("its card has no `{name}`"),
  })?;

  serde_json::from_value(value).map_err(|error| ContrastiveError::Record {
    key,
    reason: format!("its card's `{name}` does not read: {error}"),
  })
}

/// The spec and the text targets a finished run's record carries in its card: what its held-out evaluation rebuilds.
///
/// # Errors
///
/// [`ContrastiveError::Record`] when the card lacks them, and the errors of reading it.
pub(crate) fn card_spec(run: &FinishedRun) -> Result<(RunSpec, TextHandle), TrainError> {
  let card: Value = read_json(run.artifact(), CARD)?;
  let spec: RunSpec = card_field(&card, run.key(), "spec")?;
  let targets: Targets = card_field(&card, run.key(), "targets")?;

  Ok((
    spec,
    TextHandle {
      targets: targets.key,
      vectors: targets.vectors,
      dim: targets.dim,
      pieces: targets.pieces,
      card: card.get("text").cloned().unwrap_or(Value::Null),
      spec: targets.spec,
    },
  ))
}

/// The text targets a run read, as its card records them.
#[derive(serde::Serialize, serde::Deserialize)]
struct Targets {
  /// The targets' key.
  key: Key,
  /// The group hash of their vectors.
  vectors: Key,
  /// Their width.
  dim: usize,
  /// The piece counts' key.
  pieces: Option<Key>,
  /// The encoder's keyed spec.
  spec: Value,
}
