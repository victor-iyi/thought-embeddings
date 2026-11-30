//! The home page's data: `/api/meta`, `/api/now` (the live strip, matrices in motion, what needs attention, what just
//! finished), and the `now` message the tailer sends on the stream once a second when it changed.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::Serialize;
use the_io::IoError;
use the_runs::event::{Event, Line};
use the_runs::list::{RunSummary, State};
use the_runs::reader::ReadLine;
use the_store::io::Lane;
use the_store::{Key, Store};

mod disk;
mod plans;

pub(crate) use self::disk::StoreDisk;
pub use self::disk::free_bytes;
use self::disk::{StoreAttention, store_warning};
pub(crate) use self::plans::Plans;
use self::plans::{Matrix, matrices};
use super::columns::RunColumns;
use super::runs::{EventRow, EventsRoute, settle, state_name};
use super::sourced::{Row, Source};
use super::view::{Needs, io_failure, view, view_here};
use super::{FAN_OUT, ok};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::response::Response;
use crate::stream::ClaimsCache;

/// The attempt from which a run's earlier states wait for a collection.
const ATTEMPTS_WARNED: u32 = 3;

/// How many finished runs the home page shows.
pub(crate) const JUST_FINISHED: usize = 5;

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

/// What a run's own events say needs attention, read from its view: its warnings by code, a resume whose tuning
/// digest changed, a score with no floor, and for a run that died, the units it did since its last state. Only the
/// lines the view noted as they came are read.
pub(crate) fn attention_in_view(view: &RunColumns, summary: &RunSummary) -> Vec<Attention> {
  let (last_unit, last_state_unit) = view.last_units();

  attention_of_noted(
    view.attention_lines().map(|line| &line.line),
    last_unit,
    last_state_unit,
    summary,
  )
}

/// What `lines` say needs attention for `summary`'s run, in their order.
#[cfg(test)]
fn attention_in_lines<'a>(lines: impl Iterator<Item = &'a ReadLine> + Clone, summary: &RunSummary) -> Vec<Attention> {
  let kept = lines.filter(|line| !line.lost);
  let last_unit = kept.clone().map(|line| line.line.u).max().unwrap_or(0);
  let last_state_unit = kept
    .clone()
    .filter_map(|line| match &line.line.event {
      Event::State { unit, .. } => Some(*unit),
      _ => None,
    })
    .max()
    .unwrap_or(0);

  attention_of_noted(kept, last_unit, last_state_unit, summary)
}

/// What the lines that are not lost say needs attention for `summary`'s run, in their order (a line that says
/// nothing is passed over), then for a run that died the units between `last_state_unit` and `last_unit`.
fn attention_of_noted<'a>(
  lines: impl Iterator<Item = &'a ReadLine>,
  last_unit: u64,
  last_state_unit: u64,
  summary: &RunSummary,
) -> Vec<Attention> {
  let run = summary.key;
  let mut found: Vec<Attention> = lines
    .filter_map(|line| {
      let (code, text) = noted(&line.line)?;

      Some(Attention {
        run,
        name: summary.name.clone(),
        state: summary.state,
        code: code.to_owned(),
        text: text.to_owned(),
        count: None,
        command: None,
        source: Source::of_line(&run, line.source, line.line.seq),
      })
    })
    .collect();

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

  found
}

/// What `line` says needs attention, as a code and its words: a warning, a resume whose tuning digest changed, or a
/// score with no floor; `None` for a line that says nothing. Shown through [`attention_in_view`] by the `#[cfg(test)]`
/// test `now_equals_todays_reply_but_trails`.
pub(crate) fn noted(line: &Line) -> Option<(&str, &str)> {
  match &line.event {
    Event::Warn { code, text } => Some((code, text)),
    Event::Resume { same, .. } if !same.tuning => Some(("tuning_changed", "resumed with a different tuning digest")),
    Event::Score { card, .. } if no_floor(card.get()) => Some(("floors_missing", "a score was computed with no floor")),
    _ => None,
  }
}

/// Whether a trail shows `line`: a line of one of [`TRAIL_KINDS`]. Shown through `/api/now` by the `#[cfg(test)]`
/// test `now_carries_each_live_runs_trail_as_the_events_reply_would`.
pub(crate) fn in_trail(line: &Line) -> bool {
  TRAIL_KINDS.contains(&line.event.kind().name())
}

/// What a run's own events say needs attention, from a reader of its own: the answer before views, which the tests
/// compare the view's with.
#[cfg(test)]
pub(crate) fn attention_in_events(store: &Store, summary: &RunSummary) -> Result<Vec<Attention>, DashError> {
  let reader = the_runs::open(store, &summary.key.to_hex())?;

  Ok(attention_in_lines(reader.lines().iter(), summary))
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

/// The home page's data with no event read: counts, the newest heartbeat, live rows, matrices in motion, what the
/// summaries say needs attention, and the runs just finished.
#[derive(Clone, Debug, Serialize)]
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
  /// Each open run's score, selection and state lines, as its events reply sends them; only in `/api/now`.
  #[serde(skip_serializing_if = "Option::is_none")]
  trails: Option<Vec<Trail>>,
}

/// One open run's trail: its `score`, `selection` and `state` lines, as `events?kinds=score,selection,state` sends them.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct Trail {
  /// The run.
  run: Key,
  /// Its lines, every page joined.
  lines: Vec<EventRow>,
}

/// The kinds of line a trail holds.
const TRAIL_KINDS: [&str; 3] = ["score", "selection", "state"];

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
    trails: None,
  })
}

/// The runs whose own events `/api/now` reads for attention: the open, failed and stale ones.
fn read_for_attention(summary: &RunSummary) -> bool {
  is_live(summary.state) || matches!(summary.state, State::Failed | State::Stale)
}

/// `run`'s trail from its view.
fn trail_of(run: &Key, view: &RunColumns) -> Trail {
  let route = EventsRoute::of_kinds(&run.to_hex(), &TRAIL_KINDS);

  Trail {
    run: *run,
    lines: route.page_up_to(run, view.trail_lines(), usize::MAX).0,
  }
}

/// The `now` data of `/api/now` before any event is read, and the summaries it was made of.
///
/// # Errors
///
/// The errors of listing the runs and reading the plans.
fn now_head(shared: &Shared) -> Result<(Now, Vec<RunSummary>), DashError> {
  let store = &shared.store;
  let mut summaries = super::list_runs(store)?;
  settle(shared, &mut summaries);

  let now = now_message(
    store,
    &mut crate::locked(&shared.plans),
    &summaries,
    shared.disk.as_ref(),
    Some(&shared.claims),
    |summary| Row::of(store, summary.clone()),
  )?;

  Ok((now, summaries))
}

/// `GET /api/now`: the `now` data, with what open, failed and stale runs' own events say needs attention, and each
/// open run's trail, every view read here.
pub(super) fn now(shared: &Shared) -> Result<Response, DashError> {
  let (mut now, summaries) = now_head(shared)?;

  for summary in summaries.iter().filter(|summary| read_for_attention(summary)) {
    match view_here(shared, summary.key, Needs::Lines, |view| {
      attention_in_view(view, summary)
    }) {
      Ok(found) => now.attention.extend(found),
      Err(error) => tracing::warn!(run = %summary.key, %error, "a run's events did not read"),
    }
  }

  let mut trails = Vec::new();

  for summary in summaries.iter().filter(|summary| is_live(summary.state)) {
    match view_here(shared, summary.key, Needs::Lines, |view| trail_of(&summary.key, view)) {
      Ok(trail) => trails.push(trail),
      Err(error) => tracing::warn!(run = %summary.key, %error, "a run's trail did not read"),
    }
  }

  now.trails = Some(trails);

  ok(&now)
}

/// [`now`] on the runtime: the scan's `now` data once it caught up with the store, else a listing on the call lane;
/// then the views of the runs it reads, at most [`FAN_OUT`] at once, and the reply made on the call lane.
///
/// # Errors
///
/// The errors of listing the runs and reading the plans, and [`DashError::Cancelled`] once the server stops.
pub(super) async fn now_async(shared: &Arc<Shared>) -> Result<Response, DashError> {
  let cancel = shared.cancel.clone();
  let (mut now, summaries) = if let Some(scanned) = crate::stream::caught_up(shared).await {
    (scanned.head.clone(), scanned.summaries.clone())
  } else {
    let shared = Arc::clone(shared);

    the_io::blocking(Lane::Call, &cancel, move |_| now_head(&shared))
      .await
      .map_err(io_failure)??
  };

  let wanted: Vec<&RunSummary> = summaries.iter().filter(|summary| read_for_attention(summary)).collect();
  let found = the_io::ordered(wanted.len(), FAN_OUT, cancel.child(), |at, child| {
    let summary = wanted.get(at).copied();

    async move {
      let Some(summary) = summary else {
        return Ok(Vec::new());
      };

      match view(shared, summary.key, Needs::Lines, &child, |view| {
        attention_in_view(view, summary)
      })
      .await
      {
        Ok(found) => Ok(found),
        Err(DashError::Cancelled) => Err(IoError::Cancelled),
        Err(error) => {
          tracing::warn!(run = %summary.key, %error, "a run's events did not read");
          Ok(Vec::new())
        }
      }
    }
  })
  .await
  .map_err(io_failure)?;
  now.attention.extend(found.into_iter().flatten());

  let live: Vec<Key> = summaries
    .iter()
    .filter(|summary| is_live(summary.state))
    .map(|summary| summary.key)
    .collect();
  let trails = the_io::ordered(live.len(), FAN_OUT, cancel.child(), |at, child| {
    let run = live.get(at).copied();

    async move {
      let Some(run) = run else { return Ok(None) };

      match view(shared, run, Needs::Lines, &child, |view| trail_of(&run, view)).await {
        Ok(trail) => Ok(Some(trail)),
        Err(DashError::Cancelled) => Err(IoError::Cancelled),
        Err(error) => {
          tracing::warn!(%run, %error, "a run's trail did not read");
          Ok(None)
        }
      }
    }
  })
  .await
  .map_err(io_failure)?;
  now.trails = Some(trails.into_iter().flatten().collect());

  the_io::blocking(Lane::Call, &cancel, move |_| ok(&now))
    .await
    .map_err(io_failure)?
}
