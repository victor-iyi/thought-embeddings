//! `the train ...`: plans, single runs, the run matrix and its workers.
//!
//! Every action is a thin layer over one library call of [`the::train`]: [`plan`](fn@the::train::plan),
//! [`run`](fn@the::train::run), [`matrix`](fn@the::train::matrix) and [`work`](fn@the::train::work). An experiment
//! is a name in the catalogue of the workspace that encloses the working directory, and its text model is looked up
//! in that workspace's registry; no flag names a workspace.
//!
//! - `plan` prints a plan's keys and states and trains nothing; with `--remote` the plan goes to the tier and its key
//!   is printed, and `--push-inputs` uploads the inputs the tier lacks.
//! - `run` trains one run of a catalogue experiment, or a recipe file with `--scratch`. The same command continues a
//!   run that was stopped, interrupted or killed.
//! - `matrix` starts one `the train worker` per device on a plan; it refuses to start when the disk bound does not
//!   fit, unless `--force`.
//! - `worker` works through a published plan (`--plan KEY`, read from the store or its tier, never planned again) or
//!   plans an experiment here and works through that.
//! - `resume` starts a stopped run again from the spec its newest state records.
//!
//! Training opens the local store and attaches the tier only with `--remote`. Exit statuses: 0 done; 3 stopped by a
//! request (`the runs stop`); 130 interrupted by a signal (after a state was published, or before the first update,
//! when nothing was kept; stderr says which); 2 a usage error.
//!
//! ```sh
//! the train plan demo --dataset demo --arms base --seeds 1
//! the train run --recipe experiments/recipes/demo.toml --scratch --dataset demo --held-out R01
//! the train matrix demo --dataset demo --arms base --folds R01,R02 --seeds 1
//! the train plan demo --dataset demo --remote --push-inputs     # then, on every machine:
//! the train worker --plan <PLAN_KEY> --remote
//! ```

mod matrix;
pub(crate) mod plan;
mod resume;
mod run;
mod spec;
mod worker;

use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::{Report, Result, ensure};
use the::compute::{Compute, ComputeError, DeviceSpec, Settings};
use the::hub::Registry;
use the::store::{Cancel, Store};
use the::text::Provider;
use the::train::error::TrainError;
use the::train::recipe::DeviceName;

use crate::Cli;
use crate::host::{INTERRUPTED, open_local_store, open_store_without_publisher};

/// The exit status of a run or a worker stopped by a request (`the runs stop`, the dashboard), not by a signal.
pub(crate) const STOPPED: u8 = 3;

/// The `the train` actions and their options.
#[derive(Debug, Subcommand)]
pub enum Action {
  /// Plan an experiment on a dataset: every run's key and state; nothing trains.
  #[command(after_long_help = examples!(
    "the train plan demo --dataset zuco1",
    "the train plan demo --dataset zuco1 --arms base --folds ZAB,ZDM --seeds 1 --protocol loso",
  ))]
  Plan(plan::Args),
  /// Train one run: an experiment's arm, or a recipe file with --scratch.
  #[command(after_long_help = examples!(
    "the train run demo --dataset zuco1 --held-out ZAB",
    "the train run demo --arm base --dataset zuco1 --held-out ZAB --seed 2 --device metal --no-eval",
    "the train run --recipe experiments/recipes/demo.toml --scratch --dataset zuco1 --held-out ZAB --set budget.epochs=5",
  ))]
  Run(run::Args),
  /// Train an experiment's plan with one worker process per device.
  #[command(after_long_help = examples!(
    "the train matrix demo --dataset zuco1",
    "the train matrix demo --dataset zuco1 --arms base --devices cuda:0,cuda:1 --slots 2",
  ))]
  Matrix(matrix::Args),
  /// Work through a plan: skip what is finished, claim and train the rest.
  #[command(after_long_help = examples!(
    "the train worker demo --dataset zuco1 --device cuda:0",
    "the --remote /mnt/tier train worker --plan 9c41e0b7d2a85f36e1c07b94a2d3f58e6b10c7a9d4e2f83b5c6a71d09e4f2b8a --evaluate",
  ))]
  Worker(worker::Args),
  /// Start a stopped run again from the spec its newest state records.
  #[command(after_long_help = examples!(
    "the train resume 3f2a9c1e",
    "the train resume 3f2a9c1e --device metal --detach",
  ))]
  Resume(resume::Args),
}

/// Runs one `the train` action and returns its exit status.
///
/// # Errors
///
/// An error if the store, the catalogue, the registry or a device cannot be opened, or the library call fails. A run
/// cancelled before anything was published is reported on stderr with [`INTERRUPTED`], not as an error.
pub fn run(cli: &Cli, action: &Action, cancel: &Cancel) -> Result<ExitCode> {
  let result = match action {
    Action::Plan(args) => plan::run(cli, args, cancel),
    Action::Run(args) => run::run(cli, args, cancel),
    Action::Matrix(args) => matrix::run(cli, args, cancel),
    Action::Worker(args) => worker::run(cli, args, cancel),
    Action::Resume(args) => resume::run(cli, args, cancel),
  };

  match result {
    Err(error) if is_cancellation(&error) => {
      anstream::eprintln!("interrupted: whatever was finished is in the store; run the same command to continue");

      Ok(ExitCode::from(INTERRUPTED))
    }
    other => other,
  }
}

/// Whether `error` is a call stopped by its cancellation token, raised by training, the view or the store.
fn is_cancellation(error: &Report) -> bool {
  error.downcast_ref::<TrainError>().is_some_and(|error| match error {
    TrainError::Cancelled | TrainError::Store(the::store::StoreError::Cancelled) => true,
    TrainError::View(view) => view.is_cancelled(),
    TrainError::Verdict(verdict) => verdict.is_cancelled(),
    TrainError::Nn(nn) => nn.is_cancelled(),
    _ => false,
  }) || matches!(
    error.downcast_ref::<the::store::StoreError>(),
    Some(the::store::StoreError::Cancelled)
  )
}

/// The store a training command works in: the local store, with the tier attached only when `--remote` was given.
///
/// # Errors
///
/// An error for `--remote` with no folder and no `THE_STORE_REMOTE`, and the errors of opening the store.
pub(crate) fn store(cli: &Cli) -> Result<Store> {
  if !cli.remote_asked {
    return open_local_store(cli);
  }

  ensure!(
    cli.remote.is_some(),
    "--remote needs a tier: pass --remote DIR or set THE_STORE_REMOTE"
  );

  open_store_without_publisher(cli)
}

/// The runtime's settings under the store's local `compute` area, installed as every host installs them.
///
/// # Errors
///
/// The runtime's error when the settings cannot be installed.
fn settings(store: &Store) -> Result<Settings> {
  let settings = Settings::in_dir(store.local(the::store::Area::Compute)?);
  the::compute::init(&settings)?;

  Ok(settings)
}

/// The device `requested` names (else `THE_DEVICE`, else the first that answers), with the runtime set up under
/// the store's local `compute` area, as every host sets it up.
///
/// # Errors
///
/// The runtime's error when the settings cannot be installed, and the device's when it cannot be opened.
pub(crate) fn compute(store: &Store, requested: Option<DeviceSpec>) -> Result<Compute> {
  Ok(Compute::resolve(requested, &settings(store)?)?)
}

/// [`compute`], with `reads` (the plan, spec or run lookups the command makes) running while the device opens.
///
/// When both fail the reads' error is returned, as a command that read first would report it.
///
/// # Errors
///
/// The reads' error, else those of [`compute`].
pub(crate) fn compute_beside<T>(
  store: &Store,
  requested: Result<Option<DeviceSpec>, ComputeError>,
  reads: impl FnOnce() -> Result<T>,
) -> Result<(Compute, T)> {
  // A recipe's name that does not parse is the device's error, so the reads' error still wins over it.
  let requested = match requested {
    Ok(requested) => requested,
    Err(error) => {
      reads()?;

      return Err(error.into());
    }
  };

  the::train::host::resolve_beside(requested, &settings(store)?, reads)
}

/// The device a recipe's `device` field names, with `auto` standing for no choice: what `--device` asks for. A name
/// a stored recipe kept although this build cannot parse it is the error.
pub(crate) fn requested(device: &DeviceName) -> Result<Option<DeviceSpec>, ComputeError> {
  Ok(Some(device.spec()?).filter(|&spec| spec != DeviceSpec::Auto))
}

/// The text provider of the workspace enclosing the working directory: its registry, targets computed under
/// `compute`'s runtime settings.
///
/// # Errors
///
/// The registry's error when no workspace encloses the working directory or its registry does not read.
pub(crate) fn provider(compute: &Compute) -> Result<Provider> {
  Ok(provider_over(Registry::find()?, compute))
}

/// The text provider over `registry`, its targets computed under `compute`'s runtime settings.
pub(crate) fn provider_over(registry: Registry, compute: &Compute) -> Provider {
  Provider::new(registry).with_compute(compute.clone())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_cancellation_is_recognised_whichever_layer_raised_it() {
    assert!(is_cancellation(&Report::new(TrainError::Cancelled)));
    assert!(is_cancellation(&Report::new(TrainError::Store(
      the::store::StoreError::Cancelled
    ))));
    assert!(is_cancellation(&Report::new(the::store::StoreError::Cancelled)));
    assert!(!is_cancellation(&Report::msg("cancelled")));
  }
}
