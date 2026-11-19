//! `the runs ...`: the runs this store knows, listed, read, compared, steered, exported, kept and forgotten.
//!
//! Every action is a thin layer over [`the::runs`] (and, for `summary`, [`the::train::summary`]). A listing reads
//! pins, live folders and one small JSON per run; it walks no chain. Opening one run walks its chain once and moves
//! nothing.
//!
//! `RUN` is a run key, a unique prefix, a run name, `PLAN#index` or a `keep.<name>` pin; `PLAN` is a plan pin's
//! name (`plan.<experiment>.<dataset>.<protocol>`, with or without its `plan.`), or a prefix of a plan's key.
//!
//! ```sh
//! the runs ls --state running
//! the runs events <RUN> --follow --kinds scalars,score
//! the runs pause <RUN>; the runs resume <RUN>
//! the runs summary --plan demo.demo.loso
//! the runs prune --scratch --older-than 7d --apply
//! ```

mod control;
mod events;
mod keep;
mod lineage;
mod ls;

use std::process::ExitCode;

use clap::Subcommand;
use color_eyre::eyre::{Result, bail};
use the::runs::RunsError;
use the::runs::pins::PLAN_PREFIX;
use the::store::{Cancel, Key, Store};

use crate::Cli;
use crate::host::open_store;

/// The `the runs` actions and their options.
#[derive(Debug, Subcommand)]
pub enum Action {
  /// List the runs this store knows, newest first, with their state and attempt.
  Ls(ls::LsArgs),
  /// One run: its summary, pins and chain.
  Show(ls::ShowArgs),
  /// A run's events, in sequence order; --follow waits for more while it is live.
  Events(events::EventsArgs),
  /// The paths at which two runs' recipes and places differ.
  Diff(events::DiffArgs),
  /// Verdict's held-out leave-one-subject-out summary of a plan, per arm and seed.
  Summary(lineage::SummaryArgs),
  /// Check a run's lineage (or every run of a plan) and its held-out guard; moves nothing.
  Verify(lineage::VerifyArgs),
  /// Finish the update, publish a state and a segment, then park.
  Pause(control::Args),
  /// A parked run continues.
  Resume(control::Args),
  /// Finish the update, publish a state and a segment, leave.
  Stop(control::Args),
  /// Publish a state and a segment now, and go on.
  Seal(control::Args),
  /// Write a run's events as CSV, a `TensorBoard` event file or JSON.
  Export(events::ExportArgs),
  /// Keep a run as `keep.<name>`.
  Pin(keep::PinArgs),
  /// Forget a `keep.<name>` pin.
  Unpin(keep::UnpinArgs),
  /// Forget a run (its pins and live folder; the artifacts stay until a collection), or a plan's pin.
  Rm(keep::RmArgs),
  /// Forget scratch, failed or old runs and stale folders; reports only, unless --apply.
  Prune(keep::PruneArgs),
}

/// Runs one `the runs` action and returns its exit status.
///
/// # Errors
///
/// An error if the store cannot be opened, a run or plan is unknown, or the library call fails.
pub fn run(cli: &Cli, action: &Action, cancel: &Cancel) -> Result<ExitCode> {
  let store = open_store(cli)?;
  let json = cli.json;

  match action {
    Action::Ls(args) => ls::ls(&store, args, json),
    Action::Show(args) => ls::show(&store, args, json),
    Action::Events(args) => events::events(&store, args, json, cancel),
    Action::Diff(args) => events::diff(&store, args, json),
    Action::Summary(args) => lineage::summary(&store, args, json, cancel),
    Action::Verify(args) => lineage::verify(&store, args, json),
    Action::Pause(args) => control::send(&store, args, the::runs::control::Request::Pause, json),
    Action::Resume(args) => control::send(&store, args, the::runs::control::Request::Resume, json),
    Action::Stop(args) => control::send(&store, args, the::runs::control::Request::Stop, json),
    Action::Seal(args) => control::send(&store, args, the::runs::control::Request::Seal, json),
    Action::Export(args) => events::export(&store, args, json),
    Action::Pin(args) => keep::pin(&store, args, json),
    Action::Unpin(args) => keep::unpin(&store, args, json),
    Action::Rm(args) => keep::rm(&store, args, json),
    Action::Prune(args) => keep::prune(&store, args, json),
  }
}

/// The plan `text` names: a key, a plan pin's name (with or without `plan.`), or a unique prefix of a pinned plan's
/// key.
///
/// # Errors
///
/// No plan answers, several do, or the pins cannot be read.
fn plan_key(store: &Store, text: &str) -> Result<Key> {
  match the::runs::list::plan_key(store, text) {
    Ok(key) => Ok(key),
    Err(RunsError::UnknownRun { .. }) => {
      bail!("no plan is pinned as {text} or {PLAN_PREFIX}{text}, and no pinned plan's key starts with it")
    }
    Err(RunsError::AmbiguousRun { matches, .. }) => {
      bail!(
        "{} pinned plans' keys start with {text}: give more of the key",
        matches.len()
      )
    }
    Err(error) => Err(error.into()),
  }
}

/// A state's name in lower case, as the tables print it.
fn state_name(state: the::runs::list::State) -> String {
  serde_json::to_value(state)
    .ok()
    .and_then(|value| value.as_str().map(str::to_owned))
    .unwrap_or_else(|| format!("{state:?}").to_lowercase())
}
