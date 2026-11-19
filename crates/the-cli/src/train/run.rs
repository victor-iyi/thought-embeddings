//! `the train run`: one run, of a catalogue experiment's arm or of a recipe file with `--scratch`, to its record,
//! then its held-out evaluation. The same command continues a run that was stopped, interrupted or killed: it finds
//! the run's segments in the store by their keys and joins their chain.

use std::path::PathBuf;
use std::process::ExitCode;

use color_eyre::eyre::{Result, bail};
use serde::Serialize;
use the::compute::NUMERICS_EPOCH;
use the::runs::event::Origin;
use the::runs::segment::chain::{self, Sides};
use the::store::{Cancel, Key, Store};
use the::text::Provider;
use the::train::{Outcome, RunSpec};

use super::spec::{Wanted, spec};
use super::{STOPPED, compute, provider};
use crate::Cli;
use crate::host::INTERRUPTED;
use crate::output::emit;

/// `the train run (EXPERIMENT [--arm A] | --recipe FILE --scratch) --dataset ID --held-out S [--seed N] ...`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The experiment, by its name in the workspace's catalogue.
  #[arg(required_unless_present = "recipe", conflicts_with = "recipe")]
  experiment: Option<String>,
  /// The arm [default: the experiment's first].
  #[arg(long)]
  arm: Option<String>,
  /// A recipe file outside the catalogue; it runs only with --scratch.
  #[arg(long, value_name = "FILE")]
  recipe: Option<PathBuf>,
  /// Run a recipe file outside the catalogue: its card and every number from it are marked scratch.
  #[arg(long)]
  scratch: bool,
  /// The dataset, by id.
  #[arg(long)]
  dataset: String,
  /// The held-out subject: the fold.
  #[arg(long)]
  held_out: String,
  /// The training seed [default: the experiment's first; 0 for a scratch run].
  #[arg(long)]
  seed: Option<u64>,
  /// The protocol, when several apply.
  #[arg(long)]
  protocol: Option<String>,
  /// A scratch run's tasks [default: every task of the dataset].
  #[arg(long, value_delimiter = ',', value_name = "A,B")]
  tasks: Option<Vec<String>>,
  /// Change a recipe field by dotted path (`budget.epochs=40`); a catalogue run changes only `exec.*`.
  #[arg(long = "set", value_name = "PATH=VALUE")]
  sets: Vec<String>,
  /// The device, as `the devices` names it [default: the recipe's `exec.device`, else `THE_DEVICE`, else the first
  /// that answers].
  #[arg(long)]
  device: Option<String>,
  /// Skip the held-out evaluation after the run finishes.
  #[arg(long)]
  no_eval: bool,
  /// Seconds between two states (`exec.checkpoint.secs`); moves no key.
  #[arg(long, value_name = "SECS")]
  checkpoint_secs: Option<u64>,
  /// How batches reach the device (`exec.feed`): auto, resident or stream; moves no key.
  #[arg(long, value_name = "MODE")]
  feed: Option<String>,
}

/// What `run` prints with `--json`.
#[derive(Debug, Serialize)]
struct Printed {
  /// The run's key.
  run: Key,
  /// Its name.
  name: String,
  /// `finished`, `hit` or `stopped`.
  outcome: &'static str,
  /// The update a stop kept the state of, or began from when it kept none.
  unit: Option<u64>,
  /// Whether the stop kept a state of its own: false when it came before the attempt's first update.
  kept: Option<bool>,
  /// Who asked a stop.
  from: Option<Origin>,
  /// The held-out report's key.
  report: Option<Key>,
  /// The report's first metric, as Verdict prints it, basis included.
  headline: Option<String>,
}

/// Trains the run the arguments name and maps how it ended to an exit status.
///
/// # Errors
///
/// The errors of building the spec, opening the device and the registry, and of the run.
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  let store = super::store(cli)?;

  let mut sets = args.sets.clone();
  sets.extend(args.checkpoint_secs.map(|secs| format!("exec.checkpoint.secs={secs}")));
  sets.extend(args.feed.as_ref().map(|feed| format!("exec.feed=\"{feed}\"")));

  let wanted = Wanted {
    experiment: args.experiment.as_deref(),
    arm: args.arm.as_deref(),
    recipe: args.recipe.as_deref(),
    scratch: args.scratch,
    dataset: &args.dataset,
    held_out: &args.held_out,
    seed: args.seed,
    protocol: args.protocol.as_deref(),
    tasks: args.tasks.as_deref(),
    sets: &sets,
  };
  let spec = spec(&store, &wanted)?;

  train(&store, spec, args.device.as_deref(), !args.no_eval, cli.json, cancel)
}

/// Trains `spec` on `device` (else the recipe's, else the default) to its record or a stop, evaluates a finished run
/// when `evaluate`, prints what happened and returns its exit status: what `run` and `resume` share.
///
/// # Errors
///
/// The errors of opening the device and the registry, of the run and of its evaluation; a run another process holds
/// or another writer superseded.
pub fn train(
  store: &Store,
  mut spec: RunSpec,
  device: Option<&str>,
  evaluate: bool,
  json: bool,
  cancel: &Cancel,
) -> Result<ExitCode> {
  if let Some(device) = device {
    device.clone_into(&mut spec.recipe.exec.device);
  }

  let compute = compute(store, spec.recipe.exec.requested_device())?;
  let provider = provider(&compute)?;
  let exec = spec.recipe.exec.clone();

  let key = found(store, &spec, &provider, cancel)?;
  let probe = Some(the::dash::probe::system());
  let outcome = the::train::run(store, &spec, &compute, &exec, &provider, probe, cancel)?;

  let mut printed = Printed {
    run: key,
    name: spec.name(),
    outcome: "finished",
    unit: None,
    kept: None,
    from: None,
    report: None,
    headline: None,
  };

  let code = match outcome {
    Outcome::Finished(ref finished) | Outcome::Hit(ref finished) => {
      if matches!(outcome, Outcome::Hit(_)) {
        printed.outcome = "hit";
      }

      printed.run = finished.key();

      if evaluate {
        let report = the::train::evaluate(store, finished, &compute, cancel)?;
        printed.report = Some(report.key());
        printed.headline = Some(report.headline());
      }

      ExitCode::SUCCESS
    }
    Outcome::Stopped { unit, from, kept } => {
      printed.outcome = "stopped";
      printed.unit = Some(unit);
      printed.kept = Some(kept);
      printed.from = Some(from);

      let said = match (from, kept, unit) {
        (Origin::Signal, true, _) => {
          format!("interrupted: state at update {unit} kept; run the same command to continue")
        }
        (Origin::Signal, false, 0) => {
          "interrupted before the first update: nothing was kept; run the same command to start it".to_owned()
        }
        (Origin::Signal, false, _) => format!(
          "interrupted before this attempt's first update: nothing new was kept, the state at update {unit} remains; \
           run the same command to continue"
        ),
        (_, true, _) => format!("stopped by a request at update {unit}: state kept; run the same command to continue"),
        (_, false, _) => "stopped by a request before this attempt's first update: nothing new was kept; run the \
                          same command to continue"
          .to_owned(),
      };

      anstream::eprintln!("{said}");

      if from == Origin::Signal {
        ExitCode::from(INTERRUPTED)
      } else {
        ExitCode::from(STOPPED)
      }
    }
    refused @ (Outcome::Busy(_) | Outcome::Superseded(_)) => bail!("{}", refused.refusal(&key).unwrap_or_default()),
  };

  if json {
    emit(&printed)?;
  } else if printed.outcome != "stopped" {
    anstream::println!("{} {} ({})", printed.outcome, printed.name, printed.run);

    if let Some(headline) = &printed.headline {
      anstream::println!("held out: {headline}");
    }
  }

  Ok(code)
}

/// The key `spec` runs under, its inputs built or found first; says on stderr when the local store already holds
/// segments of that run, so the command continues after them.
///
/// # Errors
///
/// The errors of preparing the inputs and of reading the chain.
fn found(store: &Store, spec: &RunSpec, provider: &Provider, cancel: &Cancel) -> Result<Key> {
  let key = the::train::contrastive::run_key(store, spec, provider, cancel)?;

  // The local side only: the run joins the tier's links itself, and the line is about this store.
  let chain = chain::read(store, &key, NUMERICS_EPOCH, Sides::Local)?;

  anstream::eprintln!("run {} ({})", the::runs::pins::id(&key), spec.name());

  if let Some(last) = chain.links.last() {
    let units = last.units().map_or(0, |(_, most)| most);

    anstream::eprintln!(
      "found {} segment(s) of this run in the store, up to update {units}: continuing after them",
      chain.links.len()
    );
  }

  Ok(key)
}
