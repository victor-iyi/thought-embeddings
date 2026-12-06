//! The plans this store pins, each file read once, and the matrices of those with runs still to finish.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use serde::Serialize;
use the_runs::list::{RunSummary, State};
use the_runs::plan::PlanFile;
use the_store::{Key, Store};

use crate::api::sourced::Source;
use crate::error::DashError;
use crate::stream::ClaimsCache;

/// The most plans whose files the tailer keeps read.
const PLANS_KEPT: usize = 64;

/// The files of the plans this store pins, read once each: a plan never changes under its key.
#[derive(Debug, Default)]
pub(crate) struct Plans {
  /// Each plan read so far, by key, with the scan that last listed it.
  read: HashMap<Key, (PlanFile, u64)>,
  /// The plan pins as last listed, by name.
  listed: Vec<(String, Key)>,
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
      } else if let Ok(file) = crate::api::read_plan(&local, key) {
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

    self.listed = pinned;

    Ok(self.latest())
  }

  /// The plans [`Plans::pinned`] last listed, as it gave them, with no pin listed again: for a reader that knows a
  /// listing ran since it asked (the scan's pass).
  pub(crate) fn latest(&self) -> Vec<(String, Key, &PlanFile)> {
    self
      .listed
      .iter()
      .filter_map(|(name, key)| self.read.get(key).map(|(file, _)| (name.clone(), *key, file)))
      .collect()
  }
}

/// One plan with unfinished runs.
#[derive(Clone, Debug, Serialize)]
pub(super) struct Matrix {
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
pub(super) fn matrices(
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
