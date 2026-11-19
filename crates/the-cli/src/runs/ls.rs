//! `the runs ls` and `the runs show`: the runs this store knows, and one of them with its pins and chain.

use std::process::ExitCode;

use clap::builder::PossibleValuesParser;
use color_eyre::eyre::{Result, eyre};
use serde::Serialize;
use the::runs::list::{RunSummary, State};
use the::store::{Key, Store};

use super::{plan_key, state_name};
use crate::output::{clip, emit};

/// `the runs ls [--state S] [--experiment E] [--plan PLAN] [--scratch]`.
#[derive(Debug, clap::Args)]
pub struct LsArgs {
  /// Only runs in this state (pending, running, paused, stopped, finished, failed, stale, ...).
  #[arg(long, value_parser = PossibleValuesParser::new(State::ALL.map(State::name)))]
  state: Option<String>,
  /// Only runs of this experiment.
  #[arg(long)]
  experiment: Option<String>,
  /// The runs of this plan, in plan order; a run made on another machine is found on the tier.
  #[arg(long)]
  plan: Option<String>,
  /// Only scratch runs.
  #[arg(long)]
  scratch: bool,
}

/// `the runs show RUN`.
#[derive(Debug, clap::Args)]
pub struct ShowArgs {
  /// The run.
  run: String,
}

/// Lists the runs, filtered as asked.
///
/// # Errors
///
/// An unknown plan, and the listing's errors.
pub fn ls(store: &Store, args: &LsArgs, json: bool) -> Result<ExitCode> {
  let mut runs = match &args.plan {
    Some(plan) => {
      let file = the::runs::plan::read(store, &plan_key(store, plan)?)?;
      the::runs::list::plan(store, &file.runs)?
    }
    None => the::runs::list(store)?,
  };

  runs.retain(|run| {
    args.state.as_ref().is_none_or(|state| state_name(run.state) == *state)
      && args
        .experiment
        .as_ref()
        .is_none_or(|experiment| run.experiment == *experiment)
      && (!args.scratch || run.scratch)
  });

  if json {
    emit(&runs)?;
  } else {
    table(&runs);
  }

  Ok(ExitCode::SUCCESS)
}

/// Prints one line per run: state, attempt (unfinished runs only), progress, id and name.
fn table(runs: &[RunSummary]) {
  anstream::println!(
    "{:<9} {:>7} {:>13}  {:<16}  {:<8}  name",
    "state",
    "attempt",
    "done",
    "id",
    "scratch"
  );

  for run in runs {
    let attempt = if run.state == State::Finished {
      "-".to_owned()
    } else {
      run.attempt.to_string()
    };
    let done = run
      .total
      .map_or_else(|| run.done.to_string(), |total| format!("{}/{total}", run.done));

    anstream::println!(
      "{:<9} {attempt:>7} {done:>13}  {:<16}  {:<8}  {}",
      clip(&state_name(run.state), 9),
      run.id,
      if run.scratch { "scratch" } else { "" },
      run.name
    );
  }
}

/// One link of a run's chain as `show` prints it.
#[derive(Debug, Serialize)]
struct Link {
  /// Its place in the chain.
  ordinal: u64,
  /// The segment's key.
  key: Key,
  /// The attempt that sealed it.
  attempt: Option<u32>,
  /// The fewest and most units its events carry.
  units: Option<(u64, u64)>,
}

/// What `show` prints.
#[derive(Debug, Serialize)]
struct Shown {
  /// The run as a listing shows it.
  summary: RunSummary,
  /// Its pins, by name.
  pins: Vec<(String, Key)>,
  /// Its chain's links.
  links: Vec<Link>,
  /// Links that name another segment before them than the chain holds.
  forks: usize,
  /// Local copies that lost to the tier's.
  losers: usize,
  /// The record, when the run is finished.
  record: Option<Key>,
  /// Lines read.
  lines: usize,
}

/// Prints one run: its summary, pins and chain.
///
/// # Errors
///
/// An unknown run, and the errors of reading it.
pub fn show(store: &Store, args: &ShowArgs, json: bool) -> Result<ExitCode> {
  let key = the::runs::list::resolve(store, &args.run)?;
  let summary = the::runs::list::summary(store, &key)?.ok_or_else(|| eyre!("this store knows nothing of run {key}"))?;
  let pins = the::runs::pins::of_run(store, &key)?;
  let reader = the::runs::open(store, &key.to_hex())?;
  let chain = reader.chain();

  let shown = Shown {
    summary,
    pins,
    links: chain
      .links
      .iter()
      .map(|link| Link {
        ordinal: link.ordinal,
        key: link.key,
        attempt: link.attempt().map(|attempt| attempt.number),
        units: link.units(),
      })
      .collect(),
    forks: chain.forks.len(),
    losers: chain.losers.len(),
    record: reader.record().copied(),
    lines: reader.lines().len(),
  };

  if json {
    emit(&shown)?;

    return Ok(ExitCode::SUCCESS);
  }

  let summary = &shown.summary;
  anstream::println!("{} ({})", summary.name, summary.key);
  anstream::println!(
    "state {}, attempt {}, {} {}(s) done, on {} ({})",
    state_name(summary.state),
    summary.attempt,
    summary.done,
    summary.unit,
    summary.device,
    summary.host
  );

  if summary.scratch {
    anstream::println!("scratch: a recipe outside the catalogue");
  }

  for (name, key) in &shown.pins {
    anstream::println!("pin {name} -> {key}");
  }

  for link in &shown.links {
    let units = link
      .units
      .map_or_else(String::new, |(low, high)| format!("updates {low}..{high}"));
    let attempt = link
      .attempt
      .map_or_else(String::new, |number| format!("attempt {number}"));
    anstream::println!(
      "segment {} {} {attempt} {units}",
      link.ordinal,
      the::runs::pins::id(&link.key)
    );
  }

  anstream::println!(
    "{} line(s), {} fork(s), {} losing local cop(ies)",
    shown.lines,
    shown.forks,
    shown.losers
  );

  Ok(ExitCode::SUCCESS)
}
