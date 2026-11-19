//! Pins: the names that keep a run's artifacts through garbage collection, how they move over a run's life, and the
//! two commands that change them by hand, `rm` ([`forget`]) and `prune` ([`prune()`]).
//!
//! `<id>` is the first 16 hex digits of the run key.
//!
//! | Pin | Points at | Set | Cleared |
//! | --- | --- | --- | --- |
//! | `run.<id>.inputs` | the bill | [`opened`] | [`forget`] |
//! | `run.<id>.head` | the newest segment | [`sealed`] | [`finished`] |
//! | `run.<id>.best` | the newest `Weights` state | [`published`] | [`finished`] |
//! | `run.<id>.last` | the newest full state | [`published`] | [`finished`] |
//! | `run.<id>.s<unit>` | every full state, with `keep = "all"` | [`published`] | [`forget`] |
//! | `run.<id>` | the record | [`finished`] | [`forget`] |
//! | `run.<id>.report` | the held-out report | [`reported`] | [`forget`] |
//! | `plan.<experiment>.<dataset>.<protocol>` | the plan | [`plan`](crate::plan::publish) | [`forget_plan`] |
//! | `keep.<name>` | anything | [`keep`] | [`unkeep`] |
//!
//! Garbage collection follows recipe inputs from pins, so one head pin keeps a live run's whole chain, and a finished
//! run keeps its record, its bill and its report. Nothing here deletes an artifact: a collection does, later.

mod prune;

use serde::{Deserialize, Serialize};
use the_store::{Key, Store, StoreError};

pub use prune::{
  COMPUTE, DOWNLOADS, DOWNLOADS_AFTER, PruneOptions, PruneReport, Pruned, STALE_AFTER, TUNING_AFTER, prune,
};

use crate::artifacts::StatePart;
use crate::error::RunsError;
use crate::live::{self, Live, Opened};
use crate::segment::chain::Chain;

/// The prefix of every pin a run sets.
pub const RUN_PREFIX: &str = "run.";

/// The prefix of a plan's pin.
pub const PLAN_PREFIX: &str = "plan.";

/// The prefix of a pin set by hand.
pub const KEEP_PREFIX: &str = "keep.";

/// A run's short id: the first 16 hex digits of its key.
#[must_use]
pub fn id(run: &Key) -> String {
  let mut hex = run.to_hex();
  hex.truncate(16);

  hex
}

/// One of the pins a run sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pin {
  /// `run.<id>`: the record.
  Record,
  /// `run.<id>.inputs`: the bill.
  Inputs,
  /// `run.<id>.head`: the newest segment.
  Head,
  /// `run.<id>.best`: the newest `Weights` state.
  Best,
  /// `run.<id>.last`: the newest full state.
  Last,
  /// `run.<id>.report`: the held-out report.
  Report,
  /// `run.<id>.s<unit>`: a full state kept with `keep = "all"`.
  State(u64),
  /// `run.<id>.s<unit>.best`: a `Weights` state kept with `keep = "all"`.
  BestState(u64),
}

impl Pin {
  /// The pin's name for `run`.
  #[must_use]
  pub fn name(self, run: &Key) -> String {
    let id = id(run);

    match self {
      Pin::Record => format!("{RUN_PREFIX}{id}"),
      Pin::Inputs => format!("{RUN_PREFIX}{id}.inputs"),
      Pin::Head => format!("{RUN_PREFIX}{id}.head"),
      Pin::Best => format!("{RUN_PREFIX}{id}.best"),
      Pin::Last => format!("{RUN_PREFIX}{id}.last"),
      Pin::Report => format!("{RUN_PREFIX}{id}.report"),
      Pin::State(unit) => format!("{RUN_PREFIX}{id}.s{unit}"),
      Pin::BestState(unit) => format!("{RUN_PREFIX}{id}.s{unit}.best"),
    }
  }
}

/// Which states a finished run keeps pinned (`[exec] checkpoint.keep`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Keep {
  /// Nothing but the record after the end.
  #[default]
  Best,
  /// The record also holds the newest full state; no state stays pinned.
  Last,
  /// Every state stays pinned as `run.<id>.s<unit>`.
  All,
}

/// The run opened: `run.<id>.inputs` points at its bill.
///
/// # Errors
///
/// The store's error when the pin cannot be written.
pub fn opened(store: &Store, run: &Key, bill: &Key) -> Result<(), RunsError> {
  Ok(store.pin(&Pin::Inputs.name(run), bill)?)
}

/// A segment was sealed: `run.<id>.head` points at it.
///
/// # Errors
///
/// The store's error when the pin cannot be written.
pub fn sealed(store: &Store, run: &Key, segment: &Key) -> Result<(), RunsError> {
  Ok(store.pin(&Pin::Head.name(run), segment)?)
}

/// A state was published: a full state moves `run.<id>.last`, a `Weights` state `run.<id>.best`; with
/// [`Keep::All`] it is also pinned by its unit.
///
/// # Errors
///
/// The store's error when a pin cannot be written.
pub fn published(
  store: &Store,
  run: &Key,
  state: &Key,
  unit: u64,
  part: StatePart,
  keep: Keep,
) -> Result<(), RunsError> {
  let (moving, kept) = match part {
    StatePart::Full => (Pin::Last, Pin::State(unit)),
    StatePart::Weights => (Pin::Best, Pin::BestState(unit)),
  };

  store.pin(&moving.name(run), state)?;

  if keep == Keep::All {
    store.pin(&kept.name(run), state)?;
  }

  Ok(())
}

/// Moves `run.<id>.head`, `.best` and `.last` to what `chain` says: its head, and the newest state and best state a
/// link names. What an attempt does once it has walked the chain.
///
/// # Errors
///
/// The store's error when a pin cannot be written or cleared.
pub fn follow(store: &Store, run: &Key, chain: &Chain) -> Result<(), RunsError> {
  let head = chain.head().map(|link| link.key);
  let last = chain
    .links
    .iter()
    .rev()
    .find_map(|link| link.state().map(|state| state.key));
  let best = chain
    .links
    .iter()
    .rev()
    .find_map(|link| link.best().map(|best| best.key));

  for (pin, key) in [(Pin::Head, head), (Pin::Last, last), (Pin::Best, best)] {
    match key {
      Some(key) => store.pin(&pin.name(run), &key)?,
      None => {
        clear(store, &pin.name(run))?;
      }
    }
  }

  Ok(())
}

/// The run finished: `run.<id>` points at the record (whose key is the run's), and the head, best and last pins go.
/// With [`Keep::All`] the states pinned by unit stay.
///
/// # Errors
///
/// The store's error when a pin cannot be written or cleared.
pub fn finished(store: &Store, run: &Key) -> Result<(), RunsError> {
  store.pin(&Pin::Record.name(run), run)?;

  for pin in [Pin::Head, Pin::Best, Pin::Last] {
    clear(store, &pin.name(run))?;
  }

  Ok(())
}

/// The held-out evaluation published its report: `run.<id>.report` points at it.
///
/// # Errors
///
/// The store's error when the pin cannot be written.
pub fn reported(store: &Store, run: &Key, report: &Key) -> Result<(), RunsError> {
  Ok(store.pin(&Pin::Report.name(run), report)?)
}

/// Every pin of `run`, sorted by name.
///
/// # Errors
///
/// The store's error when the pins cannot be read.
pub fn of_run(store: &Store, run: &Key) -> Result<Vec<(String, Key)>, RunsError> {
  // The id has a fixed length, so this prefix matches this run's pins and no other run's.
  Ok(store.pins_with_prefix(&Pin::Record.name(run))?)
}

/// What [`forget`] changed.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Forgot {
  /// The run.
  pub run: Key,
  /// The pins cleared.
  pub pins: Vec<String>,
  /// Whether a live folder was removed.
  pub live: bool,
}

/// `the runs rm`: clears every pin of `run` and removes its live folder. It forgets; it does not erase: the artifacts
/// stay until a collection, and a start before then finds the chain by its keys.
///
/// # Errors
///
/// [`RunsError::LiveRun`] when a trainer holds the run's lock (nothing is changed), the store's errors, and
/// [`RunsError::Io`] when the live folder cannot be removed.
pub fn forget(store: &Store, run: &Key) -> Result<Forgot, RunsError> {
  let live = remove_live(store, run)?;
  let mut pins = Vec::new();

  for (name, _) in of_run(store, run)? {
    clear(store, &name)?;
    pins.push(name);
  }

  Ok(Forgot { run: *run, pins, live })
}

/// `the runs rm --plan`: clears a plan's pin; `false` when there was none.
///
/// # Errors
///
/// The store's error when the pin cannot be read or cleared, or `name` is not a plan's pin.
pub fn forget_plan(store: &Store, name: &str) -> Result<bool, RunsError> {
  if !name.starts_with(PLAN_PREFIX) {
    return Err(StoreError::InvalidPinName(name.to_owned()).into());
  }

  clear(store, name)
}

/// `the runs pin`: keeps `key` as `keep.<name>`.
///
/// # Errors
///
/// The store's error when the pin cannot be written.
pub fn keep(store: &Store, name: &str, key: &Key) -> Result<(), RunsError> {
  Ok(store.pin(&format!("{KEEP_PREFIX}{name}"), key)?)
}

/// `the runs unpin`: clears `keep.<name>`; `false` when there was none.
///
/// # Errors
///
/// The store's error when the pin cannot be cleared.
pub fn unkeep(store: &Store, name: &str) -> Result<bool, RunsError> {
  clear(store, &format!("{KEEP_PREFIX}{name}"))
}

/// Clears a pin; `false` when there was none.
///
/// # Errors
///
/// The store's error when the pin cannot be removed.
fn clear(store: &Store, name: &str) -> Result<bool, RunsError> {
  match store.unpin(name) {
    Ok(()) => Ok(true),
    Err(StoreError::PinNotFound(_)) => Ok(false),
    Err(error) => Err(error.into()),
  }
}

/// Removes `run`'s live folder unless a trainer holds it; `false` when there was none.
///
/// # Errors
///
/// [`RunsError::LiveRun`] when the lock is held, and [`RunsError::Io`] when the folder cannot be removed.
pub(crate) fn remove_live(store: &Store, run: &Key) -> Result<bool, RunsError> {
  if !live::folder(store, run)?.exists() {
    return Ok(false);
  }

  // Taking the lock is what proves no trainer holds it; the folder goes with the lock in our hand.
  match Live::open(store, run)? {
    Opened::Mine(live) => live.remove().map(|()| true),
    Opened::Busy(_) => Err(RunsError::LiveRun { run: *run }),
  }
}
