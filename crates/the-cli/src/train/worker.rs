//! `the train worker`: one long-lived worker on one device. With `--plan KEY` it reads that published plan from the
//! store or its tier and never plans; with an experiment it plans here first. It skips finished runs, claims and
//! trains the others, and says what it did with each: as text, or as one `--json` document.

use std::process::ExitCode;

use color_eyre::eyre::{Result, ensure, eyre};
use the::compute::DeviceSpec;
use the::hub::Registry;
use the::runs::live::host_name;
use the::store::{Cancel, Key};
use the::train::Plan;
use the::train::matrix::{WorkOptions, WorkOutcome};

use super::plan::{Selection, make};
use super::{STOPPED, compute_beside, provider_over};
use crate::Cli;
use crate::closed::device;
use crate::output::emit;

/// `the train worker (EXPERIMENT --dataset ID | --plan PLAN_KEY) [--device D] [--slots N] [--remote] [--name OWNER]`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The experiment to plan here and work through, by its name in the workspace's catalogue.
  #[arg(conflicts_with = "plan", requires = "dataset")]
  experiment: Option<String>,
  /// The dataset the experiment is planned on, by id.
  #[arg(long)]
  dataset: Option<String>,
  /// A published plan, by its key: read from the store or its tier, never planned again.
  #[arg(long, value_name = "KEY", required_unless_present = "experiment")]
  plan: Option<Key>,
  /// The device, as `the devices ls` names it [default: `THE_DEVICE`, else the first that answers].
  #[arg(long, value_parser = device::<DeviceSpec>())]
  device: Option<DeviceSpec>,
  /// Runs trained at once, in place of the recipe's `exec.slots` [default: the recipe's (auto)].
  #[arg(long, value_name = "N", value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
  slots: Option<usize>,
  /// The worker's name on the tier [default: `<host>-0-<device>`].
  #[arg(long, value_name = "OWNER")]
  name: Option<String>,
  /// Evaluate each finished run on its held-out subject at once.
  #[arg(long)]
  evaluate: bool,
}

/// Works through the plan the arguments name and prints what happened to each run.
///
/// # Errors
///
/// A plan that cannot be read or made, a device or registry that cannot be opened, and the worker's errors (an
/// input missing on both sides ends with the command that uploads it).
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  let store = super::store(cli)?;

  // The plan is read (or made) while the device opens.
  let (compute, (plan, registry)) = compute_beside(&store, Ok(args.device), || {
    let plan = match (&args.plan, &args.experiment) {
      (Some(key), _) => Plan::read(&store, key)?,
      (None, Some(experiment)) => {
        let dataset = args
          .dataset
          .as_deref()
          .ok_or_else(|| eyre!("--dataset names the dataset"))?;
        let selection = Selection {
          dataset: dataset.to_owned(),
          arms: None,
          folds: None,
          seeds: None,
          protocol: None,
        };

        make(
          &store,
          experiment,
          dataset,
          &selection.options(cli.remote_asked, false),
          cancel,
        )?
      }
      (None, None) => return Err(eyre!("name a plan with --plan KEY, or an experiment and --dataset")),
    };

    Ok((plan, Registry::find()?))
  })?;

  let provider = provider_over(registry, &compute);

  let owner = args
    .name
    .clone()
    .unwrap_or_else(|| format!("{}-0-{}", host_name(), compute.identity().id));
  ensure!(!owner.is_empty(), "--name must not be empty");

  let exec = plan.runs.first().map_or_default(|run| run.spec.recipe.exec.clone());
  let options = WorkOptions {
    slots: args.slots.unwrap_or(0),
    remote: cli.remote_asked,
    exec,
    evaluate: args.evaluate,
    ..WorkOptions::new(owner)
  };

  let outcome = the::train::work(&store, &plan, &compute, &options, &provider, cancel)?;

  if cli.json {
    emit(&serde_json::json!({ "plan": plan.key, "outcome": outcome }))?;
  } else {
    print(&plan.key, &outcome);
  }

  Ok(if outcome.stopped.is_some() {
    ExitCode::from(STOPPED)
  } else if outcome.failed.is_empty() && outcome.refused.is_empty() {
    ExitCode::SUCCESS
  } else {
    ExitCode::FAILURE
  })
}

/// Prints each list of the outcome that is not empty, the arenas, and why runs were refused or failed.
fn print(plan: &Key, outcome: &WorkOutcome) {
  anstream::println!("plan {plan}");

  for (what, runs) in [
    ("finished", &outcome.finished),
    ("hits", &outcome.hits),
    ("busy elsewhere", &outcome.skipped_busy),
    ("superseded", &outcome.superseded),
    ("finished but not pushed to the tier", &outcome.unpushed),
  ] {
    if !runs.is_empty() {
      let ids: Vec<String> = runs.iter().map(|run| the::runs::pins::id(run).to_string()).collect();
      anstream::println!("{what}: {} ({})", runs.len(), ids.join(", "));
    }
  }

  if !outcome.unpushed.is_empty() {
    anstream::println!("other machines train those again until a worker on this store pushes them");
  }

  if let Some(stopped) = &outcome.stopped {
    anstream::println!("stopped at run {}", the::runs::pins::id(stopped));
  }

  for (what, runs) in [("failed", &outcome.failed), ("refused", &outcome.refused)] {
    for (run, why) in runs {
      anstream::println!("{what}: {}: {why}", the::runs::pins::id(run));
    }
  }

  let arenas = &outcome.arenas;
  anstream::println!(
    "arenas: {} built, {} shared, {} unshared, at most {} held",
    arenas.built,
    arenas.shared,
    arenas.unshared,
    arenas.most_held
  );
}
