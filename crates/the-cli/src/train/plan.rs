//! `the train plan`: an experiment's runs on a dataset, each with its key and state; nothing trains. With `--remote`
//! the plan and its bills go to the tier and its key is printed; `--push-inputs` also uploads the inputs it lacks.

use std::process::ExitCode;

use color_eyre::eyre::{Result, ensure};
use serde::Serialize;
use the::hub::Registry;
use the::runs::list::State;
use the::store::{Cancel, Key, Store};
use the::text::Provider;
use the::train::catalog::ProtocolName;
use the::train::{Catalog, Plan, PlanOptions};

use crate::Cli;
use crate::closed::closed;
use crate::output::{emit, human_bytes};

/// Which part of an experiment's matrix to take; shared by `plan`, `matrix` and `worker`.
#[derive(Debug, Clone, clap::Args)]
pub struct Selection {
  /// The dataset it is planned on, by id.
  #[arg(long)]
  pub dataset: String,
  /// The arms, by name [default: every arm].
  #[arg(long, value_delimiter = ',', value_name = "ARM,..")]
  pub arms: Option<Vec<String>>,
  /// The folds, by held-out subject [default: every fold of the protocol on the dataset].
  #[arg(long, value_delimiter = ',', value_name = "SUBJECT,..")]
  pub folds: Option<Vec<String>>,
  /// The seeds, among the experiment's [default: all of them].
  #[arg(long, value_delimiter = ',', value_name = "SEED,..")]
  pub seeds: Option<Vec<u64>>,
  /// The protocol, when the experiment is scored under several.
  #[arg(long, value_parser = closed::<ProtocolName>())]
  pub protocol: Option<ProtocolName>,
}

impl Selection {
  /// The library's options for this selection; `remote` and `push_inputs` as the command line asks.
  pub fn options(&self, remote: bool, push_inputs: bool) -> PlanOptions {
    PlanOptions {
      protocol: self.protocol.map(|protocol| protocol.name().to_owned()),
      arms: self.arms.clone(),
      folds: self.folds.clone(),
      seeds: self.seeds.clone(),
      remote,
      push_inputs,
    }
  }
}

/// `the train plan EXPERIMENT --dataset ID [--arms ..] [--folds ..] [--seeds ..] [--remote [--push-inputs]]`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The experiment, by its name in the workspace's catalogue.
  experiment: String,
  /// The part of its matrix.
  #[command(flatten)]
  selection: Selection,
  /// With `--remote`: also upload the inputs the tier lacks, not only list them (the owner starts large transfers).
  #[arg(long)]
  push_inputs: bool,
}

/// One planned run as `plan` prints it.
#[derive(Debug, Serialize)]
struct Row {
  /// Its name.
  name: String,
  /// Its key.
  key: Key,
  /// The bill of inputs it reads.
  bill: Key,
  /// The arm.
  arm: String,
  /// The held-out subject.
  held_out: String,
  /// The seed.
  seed: u64,
  /// Its state in this store (and on the tier, with `--remote`).
  state: State,
}

/// An input the tier lacked, with its size.
#[derive(Debug, Serialize)]
struct Missing {
  /// Its key.
  key: Key,
  /// Its bytes.
  bytes: u64,
}

/// The plan as `plan` prints it.
#[derive(Debug, Serialize)]
struct Printed {
  /// The `train.plan` artifact's key.
  key: Key,
  /// The experiment.
  experiment: String,
  /// The dataset.
  dataset: String,
  /// The protocol.
  protocol: String,
  /// The dataset index the plan names.
  index: Key,
  /// Whether the plan went to the tier.
  remote: bool,
  /// Whether the inputs the tier lacked were uploaded.
  pushed: bool,
  /// The runs, in plan order.
  runs: Vec<Row>,
  /// With `--remote`: the inputs the tier lacked.
  missing: Vec<Missing>,
}

/// Plans `args.experiment` and prints its keys and states.
///
/// # Errors
///
/// `--push-inputs` without `--remote`, the catalogue's, the registry's and the planner's errors.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  ensure!(
    cli.remote_asked || !args.push_inputs,
    "--push-inputs uploads to the tier: give --remote too"
  );

  let store = super::store(cli)?;
  let plan = make(
    &store,
    &args.experiment,
    &args.selection.dataset,
    &args.selection.options(cli.remote_asked, args.push_inputs),
    cancel,
  )?;

  let printed = printed(&store, &plan, cli.remote_asked, args.push_inputs)?;

  if cli.json {
    emit(&printed)?;
  } else {
    print(&printed);
  }

  Ok(ExitCode::SUCCESS)
}

/// The plan of `experiment` on `dataset` under `options`, with the workspace's catalogue and registry. Text targets
/// are computed on Flex under the store's runtime settings, whatever device trains later.
///
/// # Errors
///
/// The catalogue's, the registry's and the planner's errors.
pub fn make(store: &Store, experiment: &str, dataset: &str, options: &PlanOptions, cancel: &Cancel) -> Result<Plan> {
  let catalog = Catalog::find()?;
  let provider = Provider::new(Registry::find()?);

  Ok(the::train::plan(
    store, &catalog, experiment, dataset, options, &provider, cancel,
  )?)
}

/// The plan as printed: each run with its state, the tier's missing inputs.
///
/// # Errors
///
/// The errors of reading the plan back and listing its runs.
fn printed(store: &Store, plan: &Plan, remote: bool, pushed: bool) -> Result<Printed> {
  let file = the::runs::plan::read(store, &plan.key)?;
  let states = the::runs::list::plan(store, &file.runs)?;

  let runs = plan
    .runs
    .iter()
    .zip(states)
    .map(|(run, summary)| Row {
      name: run.name.clone(),
      key: run.key,
      bill: run.bill,
      arm: run.spec.arm.clone(),
      held_out: run.spec.held_out.clone(),
      seed: run.spec.seed,
      state: summary.state,
    })
    .collect();

  Ok(Printed {
    key: plan.key,
    experiment: plan.experiment.clone(),
    dataset: plan.dataset.clone(),
    protocol: plan.protocol.name().to_owned(),
    index: plan.index,
    remote,
    pushed: remote && pushed,
    runs,
    missing: plan
      .missing
      .iter()
      .map(|&(key, bytes)| Missing { key, bytes })
      .collect(),
  })
}

/// Prints the plan as a table, then its key and, with `--remote`, what the tier lacked.
fn print(plan: &Printed) {
  anstream::println!(
    "plan {}/{}/{}: {} run(s)",
    plan.experiment,
    plan.dataset,
    plan.protocol,
    plan.runs.len()
  );
  anstream::println!(
    "{:<10} {:<6} {:<12} {:>5}  {:<16}  name",
    "state",
    "arm",
    "held out",
    "seed",
    "key"
  );

  for row in &plan.runs {
    anstream::println!(
      "{:<10} {:<6} {:<12} {:>5}  {:<16}  {}",
      format!("{:?}", row.state).to_lowercase(),
      row.arm,
      row.held_out,
      row.seed,
      the::runs::pins::id(&row.key),
      row.name
    );
  }

  anstream::println!("plan key: {}", plan.key);

  if !plan.remote {
    return;
  }

  let bytes: u64 = plan.missing.iter().map(|missing| missing.bytes).sum();

  match (plan.missing.is_empty(), plan.pushed) {
    (true, _) => anstream::println!("the tier holds the plan and every input it names"),
    (false, true) => anstream::println!(
      "uploaded {} input(s) the tier lacked ({})",
      plan.missing.len(),
      human_bytes(bytes)
    ),
    (false, false) => anstream::println!(
      "the tier lacks {} input(s) ({}); upload them with --push-inputs",
      plan.missing.len(),
      human_bytes(bytes)
    ),
  }
}
