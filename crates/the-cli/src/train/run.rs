//! `the train run`: one run, of a catalogue experiment's arm or of a recipe file with `--scratch`, to its record,
//! then its held-out evaluation. The same command continues a run that was stopped, interrupted or killed: it finds
//! the run's segments in the store by their keys and joins their chain.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};

use color_eyre::eyre::{Result, bail};
use serde::Serialize;
use the::compute::{Compute, NUMERICS_EPOCH};
use the::hub::Registry;
use the::runs::event::Origin;
use the::runs::segment::chain::{self, Sides};
use the::store::Closed;
use the::store::{Cancel, Key, Store};
use the::train::catalog::ProtocolName;
use the::train::evaluate::GalleryReadings;
use the::train::parts::Program;
use the::train::recipe::{DeviceName, FeedMode};
use the::train::{Outcome, RunSpec};
use the::verdict::artifacts::text::TextProvider;

use super::spec::{Wanted, spec};
use super::{STOPPED, compute_beside, provider_over, requested};
use crate::Cli;
use crate::closed::{closed, device};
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
  #[arg(long, value_name = "SUBJECT")]
  held_out: String,
  /// The training seed [default: the experiment's first; 0 for a scratch run].
  #[arg(long)]
  seed: Option<u64>,
  /// The protocol, when several apply.
  #[arg(long, value_parser = closed::<ProtocolName>())]
  protocol: Option<ProtocolName>,
  /// A scratch run's tasks [default: every task of the dataset].
  #[arg(long, value_delimiter = ',', value_name = "TASK,..")]
  tasks: Option<Vec<String>>,
  /// Change a recipe field by dotted path (`budget.epochs=40`); a catalogue run changes only `exec.*`.
  #[arg(long = "set", value_name = "PATH=VALUE")]
  sets: Vec<String>,
  /// The device, as `the devices ls` names it [default: the recipe's `exec.device`, else `THE_DEVICE`, else the first
  /// that answers].
  #[arg(long, value_parser = device::<DeviceName>())]
  device: Option<DeviceName>,
  /// Skip the held-out evaluation after the run finishes; the run's states record it, so `the train resume` skips it
  /// too.
  #[arg(long)]
  no_eval: bool,
  /// How the printed headline reads a reader gallery.
  #[command(flatten)]
  headline: Headline,
  /// Seconds between two states (`exec.checkpoint.secs`); moves no key.
  #[arg(long, value_name = "SECS")]
  checkpoint_secs: Option<u64>,
  /// How batches reach the device (`exec.feed`); moves no key [default: the recipe's].
  #[arg(long, value_name = "MODE", value_parser = closed::<FeedMode>())]
  feed: Option<FeedMode>,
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

/// How a held-out report's printed headline reads a reader gallery: the flag `train run` and `train resume` share.
///
/// # Examples
///
/// ```text
/// the train run berger --dataset zuco1 --held-out ZAB --gallery-readings off
/// ```
#[derive(Clone, Copy, Debug, clap::Args)]
pub struct Headline {
  /// Whether the printed reader gallery counts the fold's gallery-only readings (a training subject's reading of a
  /// held-out stimulus) among its candidates. The report holds both; without them a held-out stimulus usually has
  /// no other reader, so nothing to score.
  #[arg(long, value_name = "WAY", default_value = "on", value_parser = closed::<GalleryReadings>())]
  pub gallery_readings: GalleryReadings,
}

/// Whether a finished run is evaluated on its held-out subject, and how its report's headline reads.
#[derive(Clone, Copy, Debug)]
pub struct Eval {
  /// Evaluate once the run finishes.
  run: bool,
  /// Which scoring of a reader gallery the headline shows.
  readings: GalleryReadings,
}

impl Eval {
  /// Evaluate when `run`, the headline read as `readings` says.
  pub const fn of(run: bool, readings: GalleryReadings) -> Self {
    Self { run, readings }
  }
}

/// Trains the run the arguments name and maps how it ended to an exit status.
///
/// # Errors
///
/// The errors of building the spec, opening the device and the registry, and of the run.
///
/// # Examples
///
/// ```text
/// the train run --recipe experiments/recipes/demo.toml --scratch --dataset demo --held-out S1             # evaluated
/// the train run --recipe experiments/recipes/demo.toml --scratch --dataset demo --held-out S1 --no-eval   # not
/// ```
pub fn run(cli: &Cli, args: &Args, cancel: &Cancel) -> Result<ExitCode> {
  let store = super::store(cli)?;

  let mut sets = args.sets.clone();
  sets.extend(args.checkpoint_secs.map(|secs| format!("exec.checkpoint.secs={secs}")));
  sets.extend(args.feed.map(|feed| format!("exec.feed=\"{}\"", feed.name())));

  let wanted = Wanted {
    experiment: args.experiment.as_deref(),
    arm: args.arm.as_deref(),
    recipe: args.recipe.as_deref(),
    scratch: args.scratch,
    dataset: &args.dataset,
    held_out: &args.held_out,
    seed: args.seed,
    protocol: args.protocol.map(Closed::name),
    tasks: args.tasks.as_deref(),
    sets: &sets,
  };

  // With `--device` the device is known before the spec is read, so the two are made side by side.
  let Some(device) = &args.device else {
    let spec = spec(&store, &wanted)?;

    return train(
      &store,
      spec,
      None,
      Eval::of(!args.no_eval, args.headline.gallery_readings),
      cli.json,
      cancel,
    );
  };

  let (compute, (mut spec, registry)) = compute_beside(&store, requested(device), || {
    Ok((spec(&store, &wanted)?, Registry::find()?))
  })?;

  spec.recipe.exec.device = device.clone();

  trained(
    &store,
    &spec,
    &compute,
    registry,
    Eval::of(!args.no_eval, args.headline.gallery_readings),
    cli.json,
    cancel,
  )
}

/// Trains `spec` on `device` (else the recipe's, else the default) to its record or a stop, evaluates a finished run
/// when `evaluate`, prints what happened and returns its exit status: what `run` and `resume` share. Every state the
/// attempt seals records `evaluate`, which a later `resume` reads back.
///
/// # Errors
///
/// The errors of opening the device and the registry, of the run and of its evaluation; a run another process holds
/// or another writer superseded.
///
/// # Examples
///
/// [`run`] and `the train resume` both end in it; the test
/// `train_resume_of_a_run_started_with_no_eval_does_not_evaluate_it` in `tests/train.rs` runs each.
pub fn train(
  store: &Store,
  mut spec: RunSpec,
  device: Option<&DeviceName>,
  eval: Eval,
  json: bool,
  cancel: &Cancel,
) -> Result<ExitCode> {
  let named = device.unwrap_or(&spec.recipe.exec.device);
  let (compute, registry) = compute_beside(store, requested(named), || Ok(Registry::find()?))?;

  if let Some(device) = device {
    spec.recipe.exec.device = device.clone();
  }

  trained(store, &spec, &compute, registry, eval, json, cancel)
}

/// Trains `spec` on `compute` with the text models of `registry`: [`train`] once the device and the registry are open.
///
/// # Errors
///
/// As [`train`], but for the opening of the device and the registry.
fn trained(
  store: &Store,
  spec: &RunSpec,
  compute: &Compute,
  registry: Registry,
  eval: Eval,
  json: bool,
  cancel: &Cancel,
) -> Result<ExitCode> {
  let provider = provider_over(registry, compute);

  // The ridge baseline trains no model and has no lifecycle: it is fitted in closed form, or found.
  if spec.recipe.program == Program::Ridge {
    return ridge(store, spec, &provider, json, cancel);
  }

  let exec = spec.recipe.exec.clone();

  // The inputs are prepared once: their key names the run here, and the same inputs train it.
  let prepared = the::train::contrastive::prepare_run(store, spec, &provider, cancel)?;
  let key = prepared.key();
  let found = found(store, &key, spec)?;

  // The run reads by its key only once an attempt has opened it, so the line waits for that; a run that opens no
  // attempt (a hit, a busy run) already reads, and gets its line once the call returns.
  let said = AtomicBool::new(false);
  let outcome = the::train::contrastive::run_prepared(store, &prepared, compute, &exec, cancel, |lifecycle| {
    lifecycle
      .with_probe(the::dash::probe::system())
      .with_evaluate(eval.run)
      .with_on_open(Box::new(|_| {
        said.store(true, Ordering::Relaxed);
        anstream::eprint!("{found}");
      }))
  })?;

  if !said.load(Ordering::Relaxed) {
    anstream::eprint!("{found}");
  }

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

      if eval.run {
        let report = the::train::evaluate(store, finished, compute, cancel)?;
        printed.report = Some(report.key());
        printed.headline = Some(report.headline_with(eval.readings));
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

/// Fits the ridge program of `spec` (or finds it) and prints its report: rows per role, the chosen strength, a grid
/// edge, and each gallery's scorecard key.
///
/// # Errors
///
/// The errors of [`the::train::ridge::ridge`] and of writing the output.
fn ridge(store: &Store, spec: &RunSpec, provider: &dyn TextProvider, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let (report, key) = the::train::ridge::ridge(store, spec, provider, cancel)?;

  if json {
    emit(&report)?;

    return Ok(ExitCode::SUCCESS);
  }

  let [train, validation, test] = report.rows;
  anstream::println!("ridge {} ({key})", spec.name());
  anstream::println!(
    "readings: {train} train, {validation} validation, {test} test; {} features each",
    report.features
  );
  anstream::println!("strength {} (edge: {:?})", report.ridge, report.edge);

  for (label, card) in &report.cards {
    anstream::println!("scorecard {label}: {card}");
  }

  for missing in &report.floors_missing {
    anstream::println!("floor not computed: {missing}");
  }

  Ok(ExitCode::SUCCESS)
}

/// The lines that name the run under `key` on stderr: its id and name, and, when the local store already holds
/// segments of it, how far they go, since the command continues after them.
///
/// # Errors
///
/// The errors of reading the chain.
fn found(store: &Store, key: &Key, spec: &RunSpec) -> Result<String> {
  // The local side only: the run joins the tier's links itself, and the line is about this store.
  let chain = chain::read(store, key, NUMERICS_EPOCH, Sides::Local)?;

  let found = chain.links.last().map_or_default(|last| {
    let units = last.units().map_or(0, |(_, most)| most);

    format!(
      "found {} segment(s) of this run in the store, up to update {units}: continuing after them\n",
      chain.links.len()
    )
  });

  Ok(format!("run {} ({})\n{found}", the::runs::pins::id(key), spec.name()))
}
