//! The home page's data: `/api/meta`, `/api/now` (the live strip, matrices in motion, what needs attention, what just
//! finished), and the `now` message the tailer sends on the stream once a second when it changed.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::Serialize;
use the_runs::event::Event;
use the_runs::list::{RunSummary, State};
use the_runs::plan::PlanFile;
use the_store::{Key, Store};

mod disk;

pub(crate) use self::disk::StoreDisk;
pub use self::disk::free_bytes;
use self::disk::{StoreAttention, store_warning};
use super::ok;
use super::runs::{settle, state_name};
use super::sourced::{Row, Source};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::response::Response;
use crate::stream::ClaimsCache;

/// The attempt from which a run's earlier states wait for a collection.
const ATTEMPTS_WARNED: u32 = 3;

/// How many finished runs the home page shows.
pub(crate) const JUST_FINISHED: usize = 5;

/// The most plans whose files the tailer keeps read.
const PLANS_KEPT: usize = 64;

/// `GET /api/meta`: the store, the host, what this binary was built with, and whether control is on.
pub(super) fn meta(shared: &Shared) -> Result<Response, DashError> {
  ok(&serde_json::json!({
    "store": shared.store.root(),
    "remote": shared.store.has_remote(),
    "host": shared.host,
    "version": shared.host.version,
    "built": shared.host.built,
    "control": shared.guard.control(),
    "token_in_url": shared.guard.url_token().is_some(),
    "schema": the_runs::event::SCHEMA,
  }))
}

/// One thing the Needs-attention panel shows: a run, a code, the words, and where it was read.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Attention {
  /// The run.
  run: Key,
  /// Its name.
  name: String,
  /// Its state.
  state: State,
  /// A short stable code.
  code: String,
  /// The words.
  text: String,
  /// A count the code carries: attempts, units since the last state.
  #[serde(skip_serializing_if = "Option::is_none")]
  count: Option<u64>,
  /// A command to copy.
  #[serde(skip_serializing_if = "Option::is_none")]
  command: Option<String>,
  /// Where it was read.
  source: Source,
}

/// What the summaries alone say needs attention: failed and stale runs, runs at their third attempt or later, scratch
/// recipes and runs of another numerics epoch.
pub(crate) fn attention_of(store: &Store, summaries: &[RunSummary]) -> Vec<Attention> {
  let mut found = Vec::new();

  for summary in summaries {
    let source = Source::of_summary(store, summary);
    let mut add = |code: &str, text: String, count: Option<u64>, command: Option<String>| {
      found.push(Attention {
        run: summary.key,
        name: summary.name.clone(),
        state: summary.state,
        code: code.to_owned(),
        text,
        count,
        command,
        source,
      });
    };

    match summary.state {
      State::Failed => add("failed", "the run ended on an error".to_owned(), None, None),
      State::Stale => add(
        "stale",
        "its lock is free and it neither stopped nor finished: it crashed".to_owned(),
        None,
        None,
      ),
      State::Foreign => add(
        "foreign",
        "it was keyed under another numerics epoch".to_owned(),
        None,
        None,
      ),
      _ => {}
    }

    if summary.attempt >= ATTEMPTS_WARNED {
      add(
        "attempts",
        format!("{} attempts: earlier states wait for a collection", summary.attempt),
        Some(u64::from(summary.attempt)),
        Some("the store gc".to_owned()),
      );
    }

    if summary.scratch {
      add("scratch", "a recipe outside the catalogue".to_owned(), None, None);
    }
  }

  found
}

/// What a run's own events say needs attention: its warnings by code, a resume whose tuning digest changed, a score
/// with no floor, and for a run that died, the units it did since its last state.
fn attention_in_events(store: &Store, summary: &RunSummary) -> Result<Vec<Attention>, DashError> {
  let reader = the_runs::open(store, &summary.key.to_hex())?;
  let run = summary.key;
  let mut found = Vec::new();
  let mut last_state_unit = 0;
  let mut last_unit = 0;

  for line in reader.lines().iter().filter(|line| !line.lost) {
    let source = Source::of_line(&run, line.source, line.line.seq);
    let mut add = |code: &str, text: String, count: Option<u64>| {
      found.push(Attention {
        run,
        name: summary.name.clone(),
        state: summary.state,
        code: code.to_owned(),
        text,
        count,
        command: None,
        source,
      });
    };

    last_unit = last_unit.max(line.line.u);

    match &line.line.event {
      Event::Warn { code, text } => add(code, text.clone(), None),
      Event::Resume { same, .. } if !same.tuning => {
        add(
          "tuning_changed",
          "resumed with a different tuning digest".to_owned(),
          None,
        );
      }
      Event::Score { card, .. } if no_floor(card.get()) => {
        add("floors_missing", "a score was computed with no floor".to_owned(), None);
      }
      Event::State { unit, .. } => last_state_unit = last_state_unit.max(*unit),
      _ => {}
    }
  }

  if matches!(summary.state, State::Failed | State::Stale) {
    found.push(Attention {
      run,
      name: summary.name.clone(),
      state: summary.state,
      code: "since_state".to_owned(),
      text: format!(
        "{} units since its last state",
        last_unit.saturating_sub(last_state_unit)
      ),
      count: Some(last_unit.saturating_sub(last_state_unit)),
      command: Some(format!("the train resume {}", the_runs::pins::id(&run))),
      source: Source::journal(run),
    });
  }

  Ok(found)
}

/// Whether a card holds a metric with an empty list of floors.
fn no_floor(card: &str) -> bool {
  serde_json::from_str::<serde_json::Value>(card).is_ok_and(|card| {
    card["metrics"].as_array().is_some_and(|metrics| {
      metrics
        .iter()
        .any(|metric| metric["floors"].as_array().is_some_and(Vec::is_empty))
    })
  })
}

/// The files of the plans this store pins, read once each: a plan never changes under its key.
#[derive(Debug, Default)]
pub(crate) struct Plans {
  /// Each plan read so far, by key, with the scan that last listed it.
  read: HashMap<Key, (PlanFile, u64)>,
  /// A counter that orders scans.
  clock: u64,
}

impl Plans {
  /// The pinned plans as (pin name, key, file), read from the local store; a plan that does not read is left out.
  ///
  /// # Errors
  ///
  /// The store's errors.
  pub(crate) fn pinned(&mut self, store: &Store) -> Result<Vec<(String, Key, &PlanFile)>, DashError> {
    let local = store.without_tier();
    let pinned = local.pins_with_prefix(the_runs::pins::PLAN_PREFIX)?;
    self.clock += 1;

    for (_, key) in &pinned {
      if let Some((_, used)) = self.read.get_mut(key) {
        *used = self.clock;
      } else if let Ok(file) = the_runs::plan::read(&local, key) {
        self.read.insert(*key, (file, self.clock));
      }
    }

    // Past the bound, the plans listed longest ago go first; those listed by this scan go last.
    while self.read.len() > PLANS_KEPT.max(pinned.len()) {
      let Some(oldest) = self.read.iter().min_by_key(|(_, (_, used))| *used).map(|(key, _)| *key) else {
        break;
      };

      self.read.remove(&oldest);
    }

    Ok(
      pinned
        .into_iter()
        .filter_map(|(name, key)| self.read.get(&key).map(|(file, _)| (name, key, file)))
        .collect(),
    )
  }
}

/// One plan with unfinished runs.
#[derive(Debug, Serialize)]
struct Matrix {
  /// Its pin.
  pin: String,
  /// Its key.
  plan: Key,
  /// The experiment.
  experiment: String,
  /// The dataset.
  dataset: String,
  /// Runs finished.
  finished: usize,
  /// Runs in all.
  total: usize,
  /// The mean wall time of a finished run, for the estimate of the rest.
  mean_finished_ms: Option<u64>,
  /// One cell per run, in plan order.
  cells: Vec<serde_json::Value>,
  /// Where the plan was read.
  source: Source,
}

/// The plans with unfinished runs, with each run's state: its local summary's, except that a run this machine has not
/// started is finished when `claims` last found its record on the tier. Those runs are handed to `claims` to ask the
/// tier about at its own cadence, never in this scan.
fn matrices(
  store: &Store,
  plans: &mut Plans,
  summaries: &[RunSummary],
  claims: Option<&ClaimsCache>,
) -> Result<Vec<Matrix>, DashError> {
  let by_key: BTreeMap<Key, &RunSummary> = summaries.iter().map(|summary| (summary.key, summary)).collect();
  let on_tier = claims.map_or_default(ClaimsCache::finished_on_tier);
  let mut unknown = BTreeSet::new();
  let mut found = Vec::new();

  // A planned run this machine has not started is listed as pending, or not at all.
  let here = |run: &Key| by_key.get(run).filter(|summary| summary.state != State::Pending);

  for (pin, key, file) in plans.pinned(store)? {
    unknown.extend(file.runs.iter().map(|run| run.key).filter(|run| here(run).is_none()));

    let states: Vec<State> = file
      .runs
      .iter()
      .map(|run| match here(&run.key) {
        Some(summary) => summary.state,
        None if on_tier.contains(&run.key) => State::Finished,
        None => State::Pending,
      })
      .collect();
    let finished = states.iter().filter(|state| **state == State::Finished).count();

    if finished == file.runs.len() {
      continue;
    }

    let durations: Vec<u64> = file
      .runs
      .iter()
      .filter_map(|run| by_key.get(&run.key))
      .filter(|summary| summary.state == State::Finished && summary.started_unix_ms > 0)
      .map(|summary| summary.updated_unix_ms.saturating_sub(summary.started_unix_ms))
      .collect();
    let mean_finished_ms = (!durations.is_empty()).then(|| durations.iter().sum::<u64>() / durations.len() as u64);

    let cells = file
      .runs
      .iter()
      .zip(&states)
      .map(|(run, state)| {
        let source = match here(&run.key) {
          Some(summary) => Source::of_summary(store, summary),
          None if *state == State::Finished => Source::artifact(run.key),
          None => Source::journal(run.key),
        };

        serde_json::json!({ "arm": run.arm, "seed": run.seed, "held_out": run.held_out, "run": run.key,
          "state": state, "source": source })
      })
      .collect();

    found.push(Matrix {
      pin,
      plan: key,
      experiment: file.experiment.clone(),
      dataset: file.dataset.clone(),
      finished,
      total: file.runs.len(),
      mean_finished_ms,
      cells,
      source: Source::artifact(key),
    });
  }

  if let Some(claims) = claims {
    claims.ask(unknown);
  }

  Ok(found)
}

/// The home page's data with no event read: counts, the newest heartbeat, live rows, matrices in motion, what the
/// summaries say needs attention, and the runs just finished.
#[derive(Debug, Serialize)]
pub(crate) struct Now {
  /// Runs by state.
  counts: BTreeMap<String, usize>,
  /// The newest heartbeat of a live run, milliseconds since the Unix epoch.
  heartbeat_unix_ms: Option<u64>,
  /// The open runs.
  live: Vec<Row>,
  /// Plans with unfinished runs.
  matrices: Vec<Matrix>,
  /// What needs attention.
  attention: Vec<Attention>,
  /// What needs attention about the store itself: its disk nearly full.
  store_attention: Vec<StoreAttention>,
  /// The last runs finished.
  just_finished: Vec<Row>,
}

/// Whether a run in `state` is open: its trainer holds or is taking its lock.
pub(crate) fn is_live(state: State) -> bool {
  matches!(
    state,
    State::Running | State::Paused | State::Preparing | State::Finishing
  )
}

/// The `now` data of `summaries`, each row shown made by `row_of`; the store's `disk` is read at its cadence, and
/// never when it is `None`; `claims` says which planned runs finished on the tier, and is told which to ask about.
///
/// # Errors
///
/// The store's errors, and those of `row_of`.
pub(crate) fn now_message(
  store: &Store,
  plans: &mut Plans,
  summaries: &[RunSummary],
  disk: Option<&StoreDisk>,
  claims: Option<&ClaimsCache>,
  mut row_of: impl FnMut(&RunSummary) -> Result<Row, DashError>,
) -> Result<Now, DashError> {
  let mut counts: BTreeMap<String, usize> = BTreeMap::new();

  for summary in summaries {
    *counts.entry(state_name(summary.state)).or_default() += 1;
  }

  let heartbeat_unix_ms = summaries
    .iter()
    .filter(|summary| is_live(summary.state))
    .map(|summary| summary.updated_unix_ms)
    .max();

  let live = summaries
    .iter()
    .filter(|summary| is_live(summary.state))
    .map(&mut row_of)
    .collect::<Result<_, _>>()?;

  let mut finished: Vec<&RunSummary> = summaries
    .iter()
    .filter(|summary| summary.state == State::Finished)
    .collect();
  finished.sort_by_key(|summary| std::cmp::Reverse(summary.updated_unix_ms));
  finished.truncate(JUST_FINISHED);

  Ok(Now {
    counts,
    heartbeat_unix_ms,
    live,
    matrices: matrices(store, plans, summaries, claims)?,
    attention: attention_of(store, summaries),
    store_attention: store_warning(disk),
    just_finished: finished.into_iter().map(row_of).collect::<Result<_, _>>()?,
  })
}

/// `GET /api/now`: the `now` data, with what open, failed and stale runs' own events say needs attention.
pub(super) fn now(shared: &Shared) -> Result<Response, DashError> {
  let store = &shared.store;
  let mut summaries = the_runs::list(store)?;
  settle(shared, &mut summaries);

  let mut now = now_message(
    store,
    &mut Plans::default(),
    &summaries,
    shared.disk.as_ref(),
    Some(&shared.claims),
    |summary| Row::of(store, summary.clone()),
  )?;

  // One reader per open, failed or stale run: a handful, read when the page opens.
  for summary in summaries
    .iter()
    .filter(|summary| is_live(summary.state) || matches!(summary.state, State::Failed | State::Stale))
  {
    match attention_in_events(store, summary) {
      Ok(found) => now.attention.extend(found),
      Err(error) => tracing::warn!(run = %summary.key, %error, "a run's events did not read"),
    }
  }

  ok(&now)
}
