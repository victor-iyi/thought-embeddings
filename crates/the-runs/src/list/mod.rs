//! Listing runs, telling their states apart, opening one, and checking its lineage.
//!
//! No listing scans the store or walks a chain. Runs are listed from three cheap sources: pins named `run.*` and
//! `plan.*`, folders under the live area, and tier claims ([`crate::claims::merge`]). Per run a listing reads its pins,
//! its live folder and one small JSON (the record's card), and shows the head pin and `status.json` as they are, for
//! display: nothing acts on them. [`plan`] asks the tier one thing per planned run it does not know, whether its record
//! exists, a window of runs per call. A run's chain is walked only when someone opens or verifies that run, with
//! [`chain::read`](crate::segment::chain::read), which moves nothing.

mod open;
mod report;
pub(crate) mod sources;
mod verify;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use the_store::{Cancel, Key, Store};

pub use crate::live::State;
pub use crate::plan::PlannedRun as Planned;
pub(crate) use open::epoch;
pub use open::{open, open_with, plan_key, resolve};
pub use report::REPORT_JSON;
pub use verify::{Break, Broken, LineageReport, verify, verify_many};

use crate::RunId;
use crate::error::RunsError;
use crate::event::Open;
use crate::live::{self, Status};
use crate::pins::{Pin, id};
use crate::segment::chain::PROBE_WINDOW;
use sources::{CardHead, Known};

/// One run as a listing shows it.
///
/// Its score fields are whole Verdict metrics as JSON, never a bare number: a listing cannot print one, because it
/// does not have one.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunSummary {
  /// The run's key.
  pub key: Key,
  /// Its short id: the first 16 hex digits of the key.
  pub id: RunId,
  /// Its name (`experiment/arm/dataset/protocol/held-out/seed`); the id when nothing here names it.
  pub name: String,
  /// Its state.
  pub state: State,
  /// A recipe outside the catalogue.
  pub scratch: bool,
  /// The experiment.
  pub experiment: String,
  /// The arm.
  pub arm: String,
  /// The dataset it is measured on.
  pub dataset: String,
  /// The held-out subjects, joined by `,`.
  pub held_out: String,
  /// The seed.
  pub seed: u64,
  /// What one unit is (`update`, `env_step`).
  pub unit: String,
  /// Units done.
  pub done: u64,
  /// Units planned, when known.
  pub total: Option<u64>,
  /// Units a second, while live.
  pub rate: Option<f64>,
  /// Seconds left, estimated, while live.
  pub eta_s: Option<f64>,
  /// When the newest attempt started, milliseconds since the Unix epoch; 0 when unknown.
  pub started_unix_ms: u64,
  /// When it was last updated: the heartbeat, or the record's publication.
  pub updated_unix_ms: u64,
  /// The machine it ran on.
  pub host: String,
  /// The device it trained on.
  pub device: String,
  /// The newest attempt's number (`open.json`, the record's card); 0 before a first start.
  pub attempt: u32,
  /// The numerics epoch it is keyed by; empty when nothing here says.
  pub epoch: String,
  /// The latest selection metric: one whole Verdict metric, with its basis.
  pub selection: Option<Box<RawValue>>,
  /// The report's first metric, the same way.
  pub headline: Option<Box<RawValue>>,
  /// The held-out report the headline was read from: the key its report pin names.
  #[serde(default)]
  pub report: Option<Key>,
}

impl RunSummary {
  /// A summary of a run nothing here describes yet: its key and state, every other field empty.
  #[must_use]
  pub fn bare(key: Key, state: State) -> Self {
    Self {
      key,
      id: id(&key),
      name: id(&key).to_string(),
      state,
      scratch: false,
      experiment: String::new(),
      arm: String::new(),
      dataset: String::new(),
      held_out: String::new(),
      seed: 0,
      unit: String::new(),
      done: 0,
      total: None,
      rate: None,
      eta_s: None,
      started_unix_ms: 0,
      updated_unix_ms: 0,
      host: String::new(),
      device: String::new(),
      attempt: 0,
      epoch: String::new(),
      selection: None,
      headline: None,
      report: None,
    }
  }

  /// A summary of a planned run, from its plan.
  #[must_use]
  pub fn planned(run: &Planned, plan: &crate::plan::PlanFile, state: State) -> Self {
    Self {
      name: run.name.clone(),
      experiment: plan.experiment.clone(),
      arm: run.arm.clone(),
      dataset: plan.dataset.clone(),
      held_out: run.held_out.clone(),
      seed: run.seed,
      epoch: plan.epoch.clone(),
      ..Self::bare(run.key, state)
    }
  }
}

/// Every run this machine knows, newest first. Reads pins, live folders and one small JSON per run; walks no chain
/// and reads no tier manifest.
///
/// A run a local plan names and nothing else describes is listed as [`State::Pending`].
///
/// # Errors
///
/// The store's errors, and [`RunsError::Io`] or [`RunsError::Json`] for a file of a live folder or a card that does
/// not read.
pub fn list(store: &Store) -> Result<Vec<RunSummary>, RunsError> {
  let local = store.without_tier();
  let known = sources::known(&local)?;
  let mut summaries: BTreeMap<Key, RunSummary> = BTreeMap::new();

  // One run after another: each costs a few small reads, and a store holds tens of runs.
  for run in known.values() {
    summaries.insert(run.key, summarize(&local, run)?);
  }

  for plan in sources::plans(&local)? {
    for run in &plan.runs {
      summaries
        .entry(run.key)
        .or_insert_with(|| RunSummary::planned(run, &plan, State::Pending));
    }
  }

  let mut summaries: Vec<RunSummary> = summaries.into_values().collect();
  summaries.sort_by(|left, right| {
    right
      .updated_unix_ms
      .cmp(&left.updated_unix_ms)
      .then_with(|| left.name.cmp(&right.name))
  });

  Ok(summaries)
}

/// One run's summary, as [`list`] shows it, without listing any other run: `None` when this machine knows nothing
/// of `run` (no pin, no live folder) and no local plan names it.
///
/// # Errors
///
/// As [`list`].
pub fn summary(store: &Store, run: &Key) -> Result<Option<RunSummary>, RunsError> {
  let local = store.without_tier();

  if let Some(known) = sources::known_one(&local, run)? {
    return summarize(&local, &known).map(Some);
  }

  for plan in sources::plans(&local)? {
    if let Some(planned) = plan.runs.iter().find(|planned| planned.key == *run) {
      return Ok(Some(RunSummary::planned(planned, &plan, State::Pending)));
    }
  }

  Ok(None)
}

/// A plan by computed keys: a run this machine knows is shown as [`list`] shows it; for any other the tier is asked
/// whether its record exists ([`State::Finished`] on another machine), else it is [`State::Pending`]. Walks no
/// chain. In plan order.
///
/// # Errors
///
/// The errors of [`list`], and the store's errors from the tier.
pub fn plan(store: &Store, planned: &[Planned]) -> Result<Vec<RunSummary>, RunsError> {
  let mut local: BTreeMap<Key, RunSummary> = list(store)?
    .into_iter()
    .filter(|summary| summary.state != State::Pending)
    .map(|summary| (summary.key, summary))
    .collect();

  // The runs this machine does not know, asked of the tier a window at a time, the answers placed by index: the
  // first failure in plan order is the one reported. The call takes a cancel that never fires: `plan` takes none.
  let unknown: Vec<Key> = planned
    .iter()
    .map(|run| run.key)
    .filter(|key| !local.contains_key(key))
    .collect();
  let never = Cancel::new();
  let mut on_tier: BTreeMap<Key, bool> = BTreeMap::new();

  for window in unknown.chunks(PROBE_WINDOW) {
    let answers = store.tier_manifests(window, &never)?;

    for (key, answer) in window.iter().zip(answers) {
      on_tier.insert(*key, answer.is_some());
    }
  }

  let mut rows = Vec::with_capacity(planned.len());

  for run in planned {
    if let Some(summary) = local.remove(&run.key) {
      rows.push(summary);
      continue;
    }

    let state = if on_tier.get(&run.key).copied().unwrap_or_default() {
      State::Finished
    } else {
      State::Pending
    };

    rows.push(RunSummary {
      name: run.name.clone(),
      arm: run.arm.clone(),
      held_out: run.held_out.clone(),
      seed: run.seed,
      ..RunSummary::bare(run.key, state)
    });
  }

  Ok(rows)
}

/// Marks as [`State::Foreign`] every summary keyed by a numerics epoch other than `epoch`.
pub fn mark_foreign(summaries: &mut [RunSummary], epoch: &str) {
  for summary in summaries {
    if !summary.epoch.is_empty() && summary.epoch != epoch {
      summary.state = State::Foreign;
    }
  }
}

/// One run's summary, from its live folder, its record and its pins, as they are.
///
/// # Errors
///
/// As [`list`].
fn summarize(local: &Store, run: &Known) -> Result<RunSummary, RunsError> {
  let key = run.key;
  let dir = live::folder(local, &key)?;
  let observed = if run.folder { live::observe(local, &key)? } else { None };
  let open = live::read_open(&dir)?;
  let record = sources::record(local, &key)?;
  let status = observed.as_ref().and_then(|seen| seen.status.clone());

  let state = match (&observed, &record) {
    (Some(seen), _) if seen.live => seen.state,
    (_, Some(_)) => State::Finished,
    (Some(seen), None) => seen.state,
    (None, None) => State::Stale,
  };

  let mut summary = RunSummary::bare(key, state);

  if let Some((artifact, card)) = &record {
    from_card(&mut summary, card);
    summary.updated_unix_ms = artifact.manifest.created_unix_ms;
  }

  if let Some(open) = &open {
    from_open(&mut summary, open);
  }

  // The lock file names when the newest attempt took the lock, whether or not it still holds it.
  if let Some(since) = observed.as_ref().and_then(|seen| seen.holder.since_unix_ms) {
    summary.started_unix_ms = since;
  }

  if let Some(status) = &status {
    from_status(&mut summary, status);
  }

  summary.epoch = sources::epoch_of(local, &key, open.as_ref())?.unwrap_or_default();

  if let Some(report) = run.pins.get(&Pin::Report.name(&key))
    && let Some(head) = report::read(local, report)?
  {
    summary.headline = head.headline();
    summary.report = Some(*report);
  }

  Ok(summary)
}

/// Fills what a record's card says.
fn from_card(summary: &mut RunSummary, card: &CardHead) {
  if !card.name.is_empty() {
    summary.name.clone_from(&card.name);
  }

  summary.experiment.clone_from(&card.experiment);
  summary.arm.clone_from(&card.arm);
  summary.dataset.clone_from(&card.dataset);
  summary.held_out = card.fold.held_out.join(",");
  summary.scratch = card.scratch;
  summary.seed = card.seed;
  summary.unit.clone_from(&card.units.unit);
  summary.done = card.units.done;
  summary.total = card.units.total;
  summary.started_unix_ms = card.started_unix_ms;
  summary.host.clone_from(&card.host.name);
  summary.device.clone_from(&card.device.id);
  summary.attempt = card.attempt.number;
  summary.selection.clone_from(&card.selection);
}

/// Fills what the newest attempt's `open.json` says.
fn from_open(summary: &mut RunSummary, open: &Open) {
  summary.name.clone_from(&open.name);
  summary.experiment.clone_from(&open.experiment);
  summary.arm.clone_from(&open.arm);
  summary.dataset.clone_from(&open.dataset);
  summary.held_out = open.fold.held_out.join(",");
  summary.scratch = open.scratch;
  summary.seed = open.seed;
  summary.unit.clone_from(&open.unit);
  summary.total = open.total.or(summary.total);
  summary.host.clone_from(&open.host.name);
  summary.attempt = summary.attempt.max(open.attempt);

  if let Some(device) = open.device.get("id").and_then(serde_json::Value::as_str) {
    device.clone_into(&mut summary.device);
  }
}

/// Fills what the heartbeat says.
fn from_status(summary: &mut RunSummary, status: &Status) {
  summary.done = summary.done.max(status.units);
  summary.total = status.total.or(summary.total);
  summary.rate = status.rate;
  summary.eta_s = status.eta_s;
  summary.updated_unix_ms = summary.updated_unix_ms.max(status.heartbeat);
  status.host.clone_into(&mut summary.host);

  if let Some(device) = &status.device {
    device.clone_into(&mut summary.device);
  }
}

#[cfg(test)]
mod tests;
