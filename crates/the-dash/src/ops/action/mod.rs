//! The actions a job runs: a closed set of kinds, each read from a `POST /api/jobs` body (every name checked as it is
//! read, an unknown field refused), checked against the workspace (its catalogue, its registry, the store's runs, the
//! compiled backends, the remote tier) and turned into the arguments of one `the` command. No value reaches a shell,
//! and none can pass for a flag.

mod check;
mod kind;
mod train;

use std::path::{Path, PathBuf};

use serde::Deserialize;
use the_hub::Registry;
use the_runs::pins::Pin;
use the_store::{Key, Store};

pub use kind::{Feed, Group, Kind, LensMethod, LensRole};

use super::host::Catalogue;
use super::{MANY, Name};
use train::{TrainMatrix, TrainRun};

/// The body of `POST /api/jobs`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Body {
  /// The action.
  pub(crate) action: Action,
}

/// An action as the page names it: its kind and its fields; a field the kind does not take is refused.
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(crate) enum Action {
  /// `the train run`.
  TrainRun(TrainRun),
  /// `the train matrix`.
  TrainMatrix(TrainMatrix),
  /// `the train resume`.
  TrainResume {
    /// The run.
    run: Name,
  },
  /// `the runs verify`.
  RunsVerify {
    /// The run.
    run: Option<Name>,
    /// Or every run of a plan.
    plan: Option<Name>,
  },
  /// `the runs summary`.
  RunsSummary {
    /// The plan.
    plan: Name,
  },
  /// `the verdict floors`.
  VerdictFloors {
    /// The dataset.
    dataset: Name,
    /// Only this fold, a row of the leave-one-subject-out folds from 0; every fold when absent.
    fold: Option<u32>,
  },
  /// `the devices warm`.
  DevicesWarm {
    /// The experiment.
    experiment: Name,
    /// The dataset.
    dataset: Name,
    /// The device.
    device: Option<Name>,
  },
  /// `the store push`.
  StorePush {
    /// The remote tier; the configured one when absent.
    remote: Option<String>,
  },
  /// `the store status`.
  StoreStatus {
    /// The remote tier; the configured one when absent.
    remote: Option<String>,
  },
  /// `the models fetch`.
  ModelsFetch {
    /// The models.
    models: Vec<Name>,
  },
  /// `the models verify`.
  ModelsVerify {
    /// The model.
    model: Name,
  },
  /// `the models pin`, which only resolves and prints: it writes nothing.
  ModelsPin {
    /// The model.
    model: Name,
  },
  /// `the models targets`.
  ModelsTargets {
    /// The dataset.
    dataset: Name,
    /// The model.
    model: Name,
  },
  /// `the ingest build`.
  IngestBuild {
    /// The dataset.
    dataset: Name,
    /// Whether what the source lacks is downloaded first.
    #[serde(default)]
    fetch: bool,
  },
  /// `the ingest verify`.
  IngestVerify {
    /// The dataset.
    dataset: Name,
  },
  /// `the lens`.
  LensRun {
    /// The run.
    run: Name,
    /// The rows read; the scored ones when absent.
    #[serde(default)]
    role: LensRole,
    /// The projection; principal components when absent.
    #[serde(default)]
    method: LensMethod,
  },
  /// `the lens compare`.
  LensCompare {
    /// Run a.
    a: Name,
    /// Run b.
    b: Name,
    /// The rows compared; the scored ones when absent.
    #[serde(default)]
    role: LensRole,
  },
}

/// What an action is checked against.
pub(crate) struct Context<'a> {
  /// The store the job works on.
  pub(crate) store: &'a Store,
  /// The workspace's experiments and datasets; `None` when the host gives none, and names are then not checked.
  pub(crate) catalogue: Option<&'a Catalogue>,
  /// The model registry; `None` when it cannot be read, and model names are then not checked.
  pub(crate) registry: Option<&'a Registry>,
  /// The backends compiled into the binary; empty when the host does not say, and devices are then not checked.
  pub(crate) backends: &'a [String],
  /// The configured remote tier.
  pub(crate) remote: Option<&'a Path>,
}

/// An action checked and turned into a command.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Planned {
  /// Its kind.
  pub(crate) kind: Kind,
  /// What the page shows.
  pub(crate) label: String,
  /// The arguments after the binary and its `--store`.
  pub(crate) args: Vec<String>,
  /// The run it trains, when known before it starts.
  pub(crate) run: Option<Key>,
  /// The folder it writes to outside the store: a push's tier.
  pub(crate) target: Option<PathBuf>,
  /// The slots of its kind it takes: a matrix one per device it trains on ([`usize::MAX`]: every slot), else one.
  pub(crate) slots: usize,
}

/// Builds the arguments of one command.
struct Args(Vec<String>);

impl Args {
  /// The command's words.
  fn new(words: &[&str]) -> Self {
    Self(words.iter().map(|word| (*word).to_owned()).collect())
  }

  /// Adds `values` as they are.
  fn push(&mut self, values: &[&str]) -> &mut Self {
    self.0.extend(values.iter().map(|value| (*value).to_owned()));
    self
  }

  /// Adds `flag value` when there is a value.
  fn flag(&mut self, flag: &str, value: Option<&str>) -> &mut Self {
    if let Some(value) = value {
      self.push(&[flag, value]);
    }

    self
  }
}

/// A resume of `run` as a job: the same whether the page's Train tab or the run's own page asks for it.
pub(crate) fn resume(run: Key) -> Planned {
  Planned {
    kind: Kind::TrainResume,
    label: format!("Resume run {}", the_runs::pins::id(&run)),
    args: Args::new(&["train", "resume", &run.to_hex()]).0,
    run: Some(run),
    target: None,
    slots: 1,
  }
}

// A run that failed before its first state has nothing to resume, but its open record names everything `the train run`
// needs. Started that way it keys to the same run when the catalogue is unchanged, and joins its chain as a new attempt.
/// How a stopped run is started again: `the train resume` when the store holds a state of it, else, for a catalogue
/// run, `the train run` from its open record; a resume, whose refusal says why, when neither applies.
pub(crate) fn resume_or_restart(store: &Store, run: Key) -> Planned {
  restart(store, &run).unwrap_or_else(|| resume(run))
}

/// `the train run` of `run` from its open record, when the store holds no state of it and it is a catalogue run with
/// one held-out subject.
fn restart(store: &Store, run: &Key) -> Option<Planned> {
  if !matches!(store.pinned(&Pin::Last.name(run)), Ok(None)) {
    return None;
  }

  let open = the_runs::live::read_open(&the_runs::live::folder(store, run).ok()?)
    .ok()
    .flatten()?;
  let [held_out] = open.fold.held_out.as_slice() else {
    return None;
  };

  if open.scratch || open.experiment.is_empty() {
    return None;
  }

  let seed = open.seed.to_string();
  let mut args = Args::new(&[
    "train",
    "run",
    &open.experiment,
    "--dataset",
    &open.dataset,
    "--held-out",
    held_out,
    "--arm",
    &open.arm,
    "--seed",
    &seed,
    "--protocol",
    &open.protocol,
  ]);
  args.flag("--device", open.device.get("id").and_then(serde_json::Value::as_str));

  Some(Planned {
    kind: Kind::TrainRun,
    label: format!(
      "Start run {} again: {}/{} on {}, held out {held_out}, seed {seed}",
      the_runs::pins::id(run),
      open.experiment,
      open.arm,
      open.dataset
    ),
    args: args.0,
    run: Some(*run),
    target: None,
    slots: 1,
  })
}

impl Action {
  /// The runs a training action asks for, for its estimate; `None` for any other action, or one whose runs the host
  /// cannot name.
  pub(crate) fn asked(&self, context: &Context<'_>) -> Option<crate::ops::estimate::Asked> {
    match self {
      Self::TrainRun(run) => run.asked(context),
      Self::TrainMatrix(matrix) => matrix.asked(context),
      _ => None,
    }
  }

  /// Its kind.
  pub(crate) const fn kind(&self) -> Kind {
    match self {
      Self::TrainRun(_) => Kind::TrainRun,
      Self::TrainMatrix(_) => Kind::TrainMatrix,
      Self::TrainResume { .. } => Kind::TrainResume,
      Self::RunsVerify { .. } => Kind::RunsVerify,
      Self::RunsSummary { .. } => Kind::RunsSummary,
      Self::VerdictFloors { .. } => Kind::VerdictFloors,
      Self::DevicesWarm { .. } => Kind::DevicesWarm,
      Self::StorePush { .. } => Kind::StorePush,
      Self::StoreStatus { .. } => Kind::StoreStatus,
      Self::ModelsFetch { .. } => Kind::ModelsFetch,
      Self::ModelsVerify { .. } => Kind::ModelsVerify,
      Self::ModelsPin { .. } => Kind::ModelsPin,
      Self::ModelsTargets { .. } => Kind::ModelsTargets,
      Self::IngestBuild { .. } => Kind::IngestBuild,
      Self::IngestVerify { .. } => Kind::IngestVerify,
      Self::LensRun { .. } => Kind::LensRun,
      Self::LensCompare { .. } => Kind::LensCompare,
    }
  }

  /// The action checked against `context` and turned into its command; the refusal's words when a field is wrong.
  pub(crate) fn plan(&self, context: &Context<'_>) -> Result<Planned, String> {
    let kind = self.kind();
    let mut target = None;

    let (label, args) = match self {
      Self::TrainRun(train) => train.command(context)?,
      Self::TrainMatrix(matrix) => matrix.command(context)?,
      Self::TrainResume { run } => return Ok(resume_or_restart(context.store, context.run(run)?)),
      Self::RunsVerify { run, plan } => verify(context, run.as_ref(), plan.as_ref())?,
      Self::RunsSummary { plan } => (
        format!("Summarise plan {plan}"),
        Args::new(&["runs", "summary", "--plan", plan]),
      ),
      Self::VerdictFloors { dataset, fold } => floors(context, dataset, *fold)?,
      Self::DevicesWarm {
        experiment,
        dataset,
        device,
      } => {
        context.experiment(experiment, dataset)?;

        if let Some(device) = device {
          context.device(device)?;
        }

        let mut args = Args::new(&["devices", "warm", experiment, "--dataset", dataset]);
        args.flag("--device", device.as_deref());
        let on = device
          .as_ref()
          .map_or_else(String::new, |device| format!(" on {device}"));

        (format!("Warm {experiment} on {dataset}{on}"), args)
      }
      Self::StorePush { remote } => {
        let tier = context.tier(remote.as_deref(), check::Use::Push)?;
        let planned = (
          format!("Push the store to {}", tier.display()),
          Args::new(&["--remote", &tier.to_string_lossy(), "store", "push"]),
        );
        target = Some(tier);

        planned
      }
      Self::StoreStatus { remote } => status(context, remote.as_deref())?,
      Self::ModelsFetch { models } => fetch(context, models)?,
      Self::ModelsVerify { model } => {
        context.model(model)?;

        (format!("Verify model {model}"), Args::new(&["models", "verify", model]))
      }
      Self::ModelsPin { model } => {
        context.model(model)?;

        (
          format!("Resolve the pin of model {model} (prints it; writes nothing)"),
          Args::new(&["models", "pin", model]),
        )
      }
      Self::ModelsTargets { dataset, model } => {
        context.dataset(dataset)?;
        context.model(model)?;

        (
          format!("Text targets of {dataset} under {model}"),
          Args::new(&["models", "targets", "--dataset", dataset, "--model", model]),
        )
      }
      Self::IngestBuild { dataset, fetch } => {
        context.dataset(dataset)?;
        let mut args = Args::new(&["ingest", "build", "--dataset", dataset]);

        if *fetch {
          args.push(&["--fetch"]);
        }

        let fetched = if *fetch { "Fetch and build" } else { "Build" };

        (format!("{fetched} dataset {dataset}"), args)
      }
      Self::IngestVerify { dataset } => {
        context.dataset(dataset)?;

        (
          format!("Verify dataset {dataset}"),
          Args::new(&["ingest", "verify", "--dataset", dataset]),
        )
      }
      Self::LensRun { run, role, method } => lens(context, run, *role, *method)?,
      Self::LensCompare { a, b, role } => lens_compare(context, a, b, *role)?,
    };

    let slots = match self {
      Self::TrainMatrix(matrix) => matrix.slots(),
      _ => 1,
    };

    Ok(Planned {
      kind,
      label,
      args: args.0,
      run: None,
      target,
      slots,
    })
  }
}

/// The label and arguments of `the store status`, with the tier `remote` names, else the configured one, else none.
fn status(context: &Context<'_>, remote: Option<&str>) -> Result<(String, Args), String> {
  let tier = match remote {
    Some(given) => Some(context.tier(Some(given), check::Use::Status)?),
    None => context.remote.map(Path::to_path_buf),
  };

  Ok(match tier {
    Some(tier) => (
      format!("Store status, with {}", tier.display()),
      Args::new(&["--remote", &tier.to_string_lossy(), "store", "status"]),
    ),
    None => ("Store status".to_owned(), Args::new(&["store", "status"])),
  })
}

/// The label and arguments of `the verdict floors` of `dataset`, every fold or only `fold`.
fn floors(context: &Context<'_>, dataset: &Name, fold: Option<u32>) -> Result<(String, Args), String> {
  context.dataset(dataset)?;

  let Some(fold) = fold else {
    return Ok((
      format!("Brain-free floors of {dataset}, every fold"),
      Args::new(&["verdict", "floors", "--dataset", dataset]),
    ));
  };

  context.fold(dataset, fold)?;

  Ok((
    format!("Brain-free floors of {dataset}, fold {fold}"),
    Args::new(&["verdict", "floors", "--dataset", dataset, "--fold", &fold.to_string()]),
  ))
}

/// The label and arguments of `the lens` over `run`'s `role` rows, projected by `method`; both flags always written,
/// so the job's command says what it reads.
fn lens(context: &Context<'_>, run: &Name, role: LensRole, method: LensMethod) -> Result<(String, Args), String> {
  let key = context.run(run)?;

  Ok((
    format!(
      "Lens read-outs of run {}, {role} rows, {method}",
      the_runs::pins::id(&key)
    ),
    Args::new(&["lens", &key.to_hex(), "--role", role.name(), "--method", method.name()]),
  ))
}

/// The label and arguments of `the lens compare`, two distinct runs named by their keys.
fn lens_compare(context: &Context<'_>, a: &Name, b: &Name, role: LensRole) -> Result<(String, Args), String> {
  let (a, b) = (context.run(a)?, context.run(b)?);

  if a == b {
    return Err("`lens_compare` names two different runs".to_owned());
  }

  Ok((
    format!(
      "Compare the spaces of runs {} and {}, {role} rows",
      the_runs::pins::id(&a),
      the_runs::pins::id(&b)
    ),
    Args::new(&["lens", "compare", &a.to_hex(), &b.to_hex(), "--role", role.name()]),
  ))
}

/// The label and arguments of `the runs verify`, of one run or of every run of a plan.
fn verify(context: &Context<'_>, run: Option<&Name>, plan: Option<&Name>) -> Result<(String, Args), String> {
  match (run, plan) {
    (Some(id), None) => {
      let key = context.run(id)?;

      Ok((
        format!("Verify run {}", the_runs::pins::id(&key)),
        Args::new(&["runs", "verify", &key.to_hex()]),
      ))
    }
    (None, Some(plan)) => Ok((
      format!("Verify every run of plan {plan}"),
      Args::new(&["runs", "verify", "--plan", plan]),
    )),
    _ => Err("`runs_verify` names a `run` or a `plan`, one of the two".to_owned()),
  }
}

/// The label and arguments of `the models fetch`, each model in the registry.
fn fetch(context: &Context<'_>, models: &[Name]) -> Result<(String, Args), String> {
  if models.is_empty() || models.len() > MANY {
    return Err(format!("`models_fetch` names from 1 to {MANY} models"));
  }

  for model in models {
    context.model(model)?;
  }

  let mut args = Args::new(&["models", "fetch"]);
  args.push(&models.iter().map(Name::as_str).collect::<Vec<_>>());
  let names: Vec<&str> = models.iter().map(Name::as_str).collect();

  Ok((format!("Fetch {}", names.join(", ")), args))
}

#[cfg(test)]
mod tests;
