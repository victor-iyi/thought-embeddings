//! `the train matrix`: an experiment's plan on one worker process per device. It plans first (a store hit when the
//! plan exists), refuses to start when the disk bound of the pending runs does not fit the store's disk unless
//! `--force`, forwards the first interrupt to every worker, and lists the plan's runs when they end.

use std::path::PathBuf;
use std::process::ExitCode;

use color_eyre::eyre::{Result, WrapErr as _, bail, eyre};
use serde::Serialize;
use the::runs::list::RunSummary;
use the::store::{Cancel, Key};
use the::train::matrix::{Fleet, WorkerExit};
use the::train::recipe::DeviceName;

use super::STOPPED;
use super::plan::{Selection, make};
use crate::Cli;
use crate::closed::device;
use crate::output::{emit, human_bytes};

/// `the train matrix EXPERIMENT --dataset ID [--arms ..] [--folds ..] [--seeds ..] [--devices D1,D2] [--slots N]
/// [--remote] [--force]`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The experiment, by its name in the workspace's catalogue.
  #[arg(required_unless_present = "recipe")]
  experiment: Option<String>,
  /// The part of its matrix.
  #[command(flatten)]
  selection: Selection,
  /// The devices, one worker each, as `the devices ls` names them; a device may repeat [default: `THE_DEVICE`, else
  /// the first that answers].
  #[arg(long, value_delimiter = ',', value_name = "DEVICE,..", value_parser = device::<DeviceName>())]
  devices: Option<Vec<DeviceName>>,
  /// Runs each worker trains at once, in place of the recipe's `exec.slots` [default: the recipe's (auto)].
  #[arg(long, value_name = "N", value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
  slots: Option<usize>,
  /// Start although the disk bound of the pending runs does not fit the store's disk.
  #[arg(long)]
  force: bool,
  /// Refused: a matrix runs catalogue experiments only.
  #[arg(long, value_name = "FILE", hide = true)]
  recipe: Option<PathBuf>,
}

/// One worker as `matrix` prints it.
#[derive(Debug, Serialize)]
struct Worker {
  /// The device.
  device: String,
  /// Its name on the tier.
  owner: String,
  /// Its exit code; `None` when a signal ended it.
  code: Option<i32>,
}

/// The disk bound as `matrix` prints it.
#[derive(Debug, Serialize)]
struct Bound {
  /// The pending runs counted.
  runs: usize,
  /// The seconds one run was estimated to take; `None` before any run of the plan finished here.
  seconds: Option<f64>,
  /// Full states (and as many `Weights` states) one attempt may leave.
  states: u64,
  /// The bound, in bytes.
  bytes: u64,
}

/// What `matrix` prints with `--json`.
#[derive(Debug, Serialize)]
struct Printed {
  /// The plan's key.
  plan: Key,
  /// The runs finished before the matrix started.
  hits: Vec<Key>,
  /// The disk bound the pending runs were checked against.
  bound: Option<Bound>,
  /// Each worker.
  workers: Vec<Worker>,
  /// Every run of the plan as it stands at the end.
  runs: Vec<RunSummary>,
  /// The bytes `the store gc --apply` would free now.
  collectable: u64,
}

/// Plans the experiment and trains its plan with one worker per device.
///
/// # Errors
///
/// A recipe file, a disk whose free space cannot be measured (without
/// `--force`), and the errors of planning and of the matrix.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  if let Some(file) = &args.recipe {
    bail!(
      "the matrix runs catalogue experiments only: {} is a recipe file, which runs with `the train run --recipe FILE \
       --scratch`, one run at a time",
      file.display()
    );
  }

  let experiment = args
    .experiment
    .as_deref()
    .ok_or_else(|| eyre!("name a catalogue experiment"))?;

  let store = super::store(cli)?;
  let options = args.selection.options(cli.remote_asked, false);
  let plan = make(&store, experiment, &args.selection.dataset, &options, cancel)?;
  let exec = plan.runs.first().map_or_default(|run| run.spec.recipe.exec.clone());

  let free_bytes = match the::dash::free_bytes(store.root()) {
    Some(free) => free,
    None if args.force => {
      tracing::warn!("the store's free space was not measured; starting anyway, as asked");
      u64::MAX
    }
    None => bail!(
      "the disk bound needs the store's free space, which cannot be measured for {}: start with --force",
      store.root().display()
    ),
  };

  let named = args
    .devices
    .as_ref()
    .map(|devices| devices.iter().map(ToString::to_string).collect());
  let devices = named.unwrap_or_else(|| {
    vec![
      the::store::env_var("THE_DEVICE")
        .and_then(|device| device.into_string().ok())
        .unwrap_or_else(|| "auto".to_owned()),
    ]
  });

  let fleet = Fleet {
    devices,
    slots: args.slots.unwrap_or(0),
    remote: cli.remote_asked,
    tier: tier(cli)?,
    exe: std::env::current_exe().wrap_err("cannot find this executable to start the workers")?,
    force: args.force,
    free_bytes,
  };

  let outcome = the::train::matrix(&store, &plan, &fleet, &exec, cancel)?;

  let printed = Printed {
    plan: plan.key,
    hits: outcome.hits,
    bound: outcome.bound.map(|bound| Bound {
      runs: bound.runs,
      seconds: bound.seconds,
      states: bound.states,
      bytes: bound.bytes,
    }),
    workers: outcome.workers.iter().map(worker).collect(),
    runs: outcome.summary,
    collectable: outcome.collectable,
  };

  if cli.json {
    emit(&printed)?;
  } else {
    print(&printed);
  }

  Ok(code(&outcome.workers))
}

/// The tier folder `--remote DIR` names, made absolute so a worker started elsewhere in the tree opens the same one;
/// `None` for a bare `--remote`, which each worker resolves as any command does.
///
/// # Errors
///
/// The working directory cannot be read to make a relative folder absolute.
fn tier(cli: &Cli) -> Result<Option<PathBuf>> {
  cli
    .remote_flag
    .clone()
    .flatten()
    .map(|folder| std::path::absolute(&folder).wrap_err_with(|| format!("cannot make {} absolute", folder.display())))
    .transpose()
}

/// One worker's exit, as printed.
fn worker(exit: &WorkerExit) -> Worker {
  Worker {
    device: exit.device.clone(),
    owner: exit.owner.clone(),
    code: exit.code,
  }
}

/// The matrix's exit status: 0 when every worker finished, 3 when one was stopped by a request, 1 when one failed.
fn code(workers: &[WorkerExit]) -> ExitCode {
  if workers
    .iter()
    .any(|exit| exit.code.is_none_or(|code| code != 0 && code != i32::from(STOPPED)))
  {
    ExitCode::FAILURE
  } else if workers.iter().any(|exit| exit.code == Some(i32::from(STOPPED))) {
    ExitCode::from(STOPPED)
  } else {
    ExitCode::SUCCESS
  }
}

/// Prints what the matrix did: hits, the bound, each worker, the plan's runs and what a collection would free.
fn print(printed: &Printed) {
  anstream::println!(
    "plan {}: {} run(s) were finished before",
    printed.plan,
    printed.hits.len()
  );

  if let Some(bound) = &printed.bound {
    anstream::println!(
      "disk bound: {} pending run(s), {} state(s) each, {}",
      bound.runs,
      bound.states,
      human_bytes(bound.bytes)
    );
  }

  for worker in &printed.workers {
    let code = worker
      .code
      .map_or_else(|| "a signal".to_owned(), |code| code.to_string());
    anstream::println!("worker {} on {}: exit {code}", worker.owner, worker.device);
  }

  for run in &printed.runs {
    anstream::println!(
      "{:<10} {:<16} {}",
      format!("{:?}", run.state).to_lowercase(),
      run.id,
      run.name
    );
  }

  anstream::println!("`the store gc --apply` would free {}", human_bytes(printed.collectable));
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_worker_stopped_by_a_request_gives_3_and_any_failure_gives_1() {
    let exit = |code| WorkerExit {
      device: "flex".to_owned(),
      owner: "host-0-flex".to_owned(),
      code,
    };

    assert_eq!(code(&[exit(Some(0)), exit(Some(0))]), ExitCode::SUCCESS);
    assert_eq!(code(&[exit(Some(0)), exit(Some(3))]), ExitCode::from(STOPPED));
    assert_eq!(code(&[exit(Some(3)), exit(Some(1))]), ExitCode::FAILURE);
    assert_eq!(code(&[exit(None)]), ExitCode::FAILURE);
  }
}
