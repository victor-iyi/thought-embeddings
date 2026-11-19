//! [`run`]: one contrastive run from its spec to its record: inputs, bill and key, then the lifecycle.

use std::collections::BTreeMap;
use std::sync::Arc;

use burn::tensor::{Tensor, TensorData};
use serde_json::{Value, json};
use the_compute::{Compute, NUMERICS_EPOCH};
use the_runs::artifacts::{CARD, publish_inputs, read_json, run_recipe};
use the_runs::event::{Fold, Host, Open, SCHEMA};
use the_runs::live::host_name;
use the_runs::pins::Pin;
use the_runs::probe::Probe;
use the_store::{Cancel, Key, Store};
use the_verdict::artifacts::text::{TextHandle, TextProvider};
use the_verdict::artifacts::unit_readings;
use the_view::{UNSET, View};

use super::inputs::{Inputs, Text, prepare, prepare_in};
use super::score::Scorer;
use super::{ContrastiveError, ContrastiveFit};
use crate::error::TrainError;
use crate::guard::TrainFrame;
use crate::keys::{InputLine, InputsBill, RunSpec};
use crate::lifecycle::{FinishedRun, Lifecycle, Outcome, RunIdentity, SelectionRule, Unit};
use crate::matrix::Arenas;
use crate::recipe::Exec;

/// Runs `spec` to its record, or to a stop: the one entry point for a first start, a resume and a hit.
///
/// The inputs are prepared first (each a store artifact, found on a rerun), so the run's key is known before anything
/// trains; a store that holds the record answers [`Outcome::Hit`] at once. `exec` says how the run executes and never
/// moves its key. `probe` samples the device once a second into the run's system stream.
///
/// # Errors
///
/// The errors of preparing the inputs (the view, the provider, Verdict), of the program, and of the lifecycle. A
/// failure after the attempt started leaves the run where the same call continues it.
///
/// # Examples
///
/// ```no_run
/// use the_compute::Compute;
/// use the_store::{Cancel, Store};
/// use the_train::catalog::{Catalog, PlanOptions};
/// use the_train::lifecycle::Outcome;
/// use the_train::recipe::Exec;
/// use the_verdict::artifacts::text::TextProvider;
///
/// /// Trains the first run of the demo plan and prints its held-out headline.
/// fn first(store: &Store, compute: &Compute, provider: &dyn TextProvider) -> Result<(), the_train::error::TrainError> {
///   let cancel = Cancel::new();
///   let options = PlanOptions::default();
///   let plan = the_train::plan(store, &Catalog::find()?, "demo", "demo", &options, provider, &cancel)?;
///   let outcome = the_train::run(store, &plan.runs[0].spec, compute, &Exec::default(), provider, None, &cancel)?;
///
///   if let Outcome::Finished(run) | Outcome::Hit(run) = outcome {
///     println!("{}", the_train::evaluate(store, &run, compute, &cancel)?.headline());
///   }
///
///   Ok(())
/// }
/// ```
pub fn run(
  store: &Store,
  spec: &RunSpec,
  compute: &Compute,
  exec: &Exec,
  provider: &dyn TextProvider,
  probe: Option<Box<dyn Probe>>,
  cancel: &Cancel,
) -> Result<Outcome, TrainError> {
  run_on(store, spec, compute, exec, provider, cancel, |lifecycle| match probe {
    Some(probe) => lifecycle.with_probe(probe),
    None => lifecycle,
  })
}

/// The key `spec` runs under, with the inputs it reads built or found first (as [`run`] does before anything trains):
/// what a status, a pause or a takeover names the run by.
///
/// # Errors
///
/// The errors of preparing the inputs.
pub fn run_key(store: &Store, spec: &RunSpec, provider: &dyn TextProvider, cancel: &Cancel) -> Result<Key, TrainError> {
  Ok(run_bill(store, spec, provider, cancel)?.1)
}

/// The bill of inputs `spec` reads and the key it runs under, every input built or found first: what [`run`] keys a
/// run by, without loading what only training reads.
///
/// # Errors
///
/// The errors of preparing the inputs.
pub fn run_bill(
  store: &Store,
  spec: &RunSpec,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<(InputsBill, Key), TrainError> {
  let inputs = prepare(store, spec, Text::Provider(provider), cancel)?;

  Ok((inputs.bill, inputs.key))
}

/// [`run`], with the lifecycle set up further by `configure` (a cadence in units, a hook at each point): what a test
/// steps in with. A host has no use for it.
///
/// # Errors
///
/// As [`run`].
#[cfg(feature = "testing")]
pub fn run_with<'a>(
  store: &'a Store,
  spec: &RunSpec,
  compute: &'a Compute,
  exec: &'a Exec,
  provider: &dyn TextProvider,
  cancel: &'a Cancel,
  configure: impl FnOnce(Lifecycle<'a>) -> Lifecycle<'a>,
) -> Result<Outcome, TrainError> {
  run_on(store, spec, compute, exec, provider, cancel, configure)
}

/// The inputs of a planned run on any machine, every one built or found (here or on the tier) in `view`, the
/// dataset opened by the plan's index key (not by its local pin) and narrowed to the run's tasks
/// ([`on_tasks`](super::inputs::on_tasks)): what a worker checks against the plan's bill, then runs.
///
/// # Errors
///
/// The errors of preparing the inputs.
pub(crate) fn planned_inputs(
  store: &Store,
  spec: &RunSpec,
  view: Arc<View>,
  provider: &dyn TextProvider,
  cancel: &Cancel,
) -> Result<Inputs, TrainError> {
  prepare_in(store, view, spec, Text::Provider(provider), cancel)
}

/// [`run`] on inputs already prepared ([`planned_inputs`]), its resident arena leased from `arenas` (the worker's
/// pool), with the lifecycle set up further by `configure` (the worker's owner and claim).
///
/// # Errors
///
/// As [`run`].
pub(crate) fn run_planned<'a>(
  store: &'a Store,
  inputs: &Inputs,
  compute: &'a Compute,
  exec: &'a Exec,
  cancel: &'a Cancel,
  arenas: &Arc<Arenas>,
  configure: impl FnOnce(Lifecycle<'a>) -> Lifecycle<'a>,
) -> Result<Outcome, TrainError> {
  run_inputs(store, inputs, compute, exec, cancel, Some(arenas), configure)
}

/// The run: inputs, bill and identity, then the lifecycle `configure` finishes setting up.
///
/// # Errors
///
/// As [`run`].
fn run_on<'a>(
  store: &'a Store,
  spec: &RunSpec,
  compute: &'a Compute,
  exec: &'a Exec,
  provider: &dyn TextProvider,
  cancel: &'a Cancel,
  configure: impl FnOnce(Lifecycle<'a>) -> Lifecycle<'a>,
) -> Result<Outcome, TrainError> {
  let inputs = prepare(store, spec, Text::Provider(provider), cancel)?;

  run_inputs(store, &inputs, compute, exec, cancel, None, configure)
}

/// The run on its prepared inputs: the bill and the identity, then the lifecycle `configure` finishes setting up. The
/// program leases its resident arena from `arenas` when it is given a pool, and builds its own otherwise.
///
/// # Errors
///
/// As [`run`].
fn run_inputs<'a>(
  store: &'a Store,
  inputs: &Inputs,
  compute: &'a Compute,
  exec: &'a Exec,
  cancel: &'a Cancel,
  arenas: Option<&Arc<Arenas>>,
  configure: impl FnOnce(Lifecycle<'a>) -> Lifecycle<'a>,
) -> Result<Outcome, TrainError> {
  let (bill, _) = publish_inputs(&store.without_tier(), &inputs.bill.lines())?;
  let identity = identity(inputs, bill.manifest.key, compute, exec)?;

  let mut lifecycle = Lifecycle::new(store, exec, cancel).with_compute(compute);

  if store.has_remote() {
    lifecycle = lifecycle.with_remote(store, host_name());
  }

  // What only training reads is loaded once the lifecycle builds the program: a run the store already holds never
  // reads its text vectors or makes its gaze features.
  configure(lifecycle).run(identity, |_| {
    let stored = unit_readings(store, &inputs.view, &inputs.frame, cancel)?;
    let scorer = Scorer::load(store, inputs, stored, cancel)?;

    let program = ContrastiveFit::new(inputs, scorer, exec, compute)?.sharing(arenas.cloned());

    Ok(Box::new(program) as Box<dyn crate::lifecycle::Program>)
  })
}

/// Who and what the run is, before anything exists: its keyed recipe, its bill, its `open` line and its card.
///
/// The card carries the spec (its `[exec]` the one the run was started with) and the bill, so a finished run's record
/// says what to rebuild for its held-out evaluation, and on which device.
///
/// # Errors
///
/// The store's error for a parameter that is not finite, and [`ContrastiveError::Read`] for a spec that does not
/// serialise.
fn identity(inputs: &Inputs, bill: Key, compute: &Compute, exec: &Exec) -> Result<RunIdentity, TrainError> {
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
    id: String::new(),
    name: spec.name(),
    experiment: spec.experiment.clone(),
    arm: spec.arm.clone(),
    scratch: spec.scratch,
    dataset: spec.dataset.clone(),
    tasks: spec.tasks.clone(),
    protocol: spec.protocol.name.clone(),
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
    numerics: json!({ "precision": spec.recipe.precision, "masks": exec.masks, "feed": exec.feed }),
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
      metric: "rank_percentile".to_owned(),
      patience: spec.recipe.budget.patience,
    },
  })
}

/// The field `name` of `artifact`'s card, read as a `T`; `key` names the run in the refusal.
///
/// # Errors
///
/// [`ContrastiveError::Record`] when the card lacks the field or it does not read, and the errors of reading the card.
fn card_field<T: serde::de::DeserializeOwned>(card: &Value, key: Key, name: &str) -> Result<T, ContrastiveError> {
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

/// The spec the newest state of the unfinished run `run` records in its card: what starting it again runs. `None` when
/// this store pins no state of it.
///
/// # Errors
///
/// [`ContrastiveError::Record`] when the pinned state is not in the store or its card holds no spec that reads, and
/// the store's errors.
///
/// # Examples
///
/// ```
/// use the_store::{Key, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path())?;
/// let run: Key = "0".repeat(64).parse()?;
///
/// assert!(the_train::stopped_spec(&store, &run)?.is_none(), "an empty store holds no state of any run");
/// # Ok(())
/// # }
/// ```
pub fn stopped_spec(store: &Store, run: &Key) -> Result<Option<RunSpec>, TrainError> {
  let Some(state) = store.pinned(&Pin::Last.name(run))? else {
    return Ok(None);
  };

  let artifact = store.get(&state)?.ok_or_else(|| ContrastiveError::Record {
    key: *run,
    reason: format!("its newest state {state} is pinned but not in the store"),
  })?;
  let card: Value = read_json(&artifact, CARD)?;

  Ok(Some(card_field(&card, *run, "spec")?))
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

/// The text targets on the device, `[stimuli, d_e]`: row `i` the vector of the splits' stimulus row `i`, zero for a
/// stimulus no training or validation reading reads.
///
/// # Errors
///
/// [`ContrastiveError::Text`] for a training or validation reading whose text has no vector, or a width that is not
/// the provider's.
pub(crate) fn text_table(
  inputs: &Inputs,
  frame: &TrainFrame,
  scorer: &Scorer,
  compute: &Compute,
) -> Result<Tensor<2>, TrainError> {
  let stimuli = inputs.splits.stimuli();
  let dim = scorer.vectors.vectors.dim();

  if dim != inputs.text.dim {
    return Err(
      ContrastiveError::Text(format!(
        "the vectors are {dim} wide; the provider said {}",
        inputs.text.dim
      ))
      .into(),
    );
  }

  let mut needed = vec![false; stimuli.len()];

  for unit in frame.train().iter().chain(frame.validation()) {
    if let Some(info) = frame.unit(*unit)
      && info.stimulus != UNSET
      && let Some(flag) = needed.get_mut(info.stimulus as usize)
    {
      *flag = true;
    }
  }

  let mut values = vec![0.0_f32; stimuli.len().max(1) * dim];

  for (row, (&id, &needed)) in stimuli.iter().zip(&needed).enumerate() {
    match scorer.text_row(id) {
      Ok(at) => {
        #[expect(clippy::cast_possible_truncation, reason = "text vectors are stored as f32")]
        for (into, &value) in values[row * dim..(row + 1) * dim]
          .iter_mut()
          .zip(scorer.vectors.vectors.row(at))
        {
          *into = value as f32;
        }
      }
      Err(error) if needed => return Err(error),
      Err(_) => {}
    }
  }

  Ok(Tensor::from_data(
    TensorData::new(values, [stimuli.len().max(1), dim]),
    compute.device(),
  ))
}
