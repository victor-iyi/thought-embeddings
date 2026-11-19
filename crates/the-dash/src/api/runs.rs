//! The run endpoints: the listing, one run, its score cards, its held-out report, its events, its lineage and
//! `verify`, and its exports. A run is opened with the one reader, whose walk is `chain::read`; nothing is moved.

use serde::Serialize;
use serde_json::value::RawValue;
use the_runs::event::{Event, Purpose};
use the_runs::list::{RunSummary, State};
use the_runs::{RunReader, RunsError, live};
use the_store::{Artifact, Key, Store};

use super::sourced::{Row, Source, rows};
use super::{ApiError, list_param, number_param, ok};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// The most lines one events reply holds; the reply names the `seq` to ask after for the rest.
const EVENTS_PAGE: usize = 5000;

/// `GET /api/runs?state=&q=&plan=`: run summaries, newest first, or a plan's in plan order.
pub(super) fn list(shared: &Shared, request: &Request) -> Result<Response, DashError> {
  let store = &shared.store;
  let mut summaries = match request.param("plan").filter(|plan| !plan.is_empty()) {
    Some(plan) => {
      let file = the_runs::plan::read(store, &plan_key(store, plan)?)?;
      the_runs::list::plan(store, &file.runs)?
    }
    None => the_runs::list(store)?,
  };

  settle(shared, &mut summaries);

  let states = list_param(request, "state");
  let query = request.param("q").unwrap_or_default().to_lowercase();

  summaries.retain(|summary| {
    let state_ok = states.is_empty() || states.contains(&state_name(summary.state).as_str());
    let query_ok = query.is_empty()
      || [
        &summary.name,
        &summary.experiment,
        &summary.arm,
        &summary.dataset,
        &summary.held_out,
      ]
      .iter()
      .any(|field| field.to_lowercase().contains(&query))
      || summary.key.to_hex().starts_with(&query);

    state_ok && query_ok
  });

  ok(&RunsReply {
    runs: rows(store, summaries)?,
  })
}

/// A listing as the server shows it: the tier's claims merged in, and runs of another numerics epoch marked foreign.
pub(crate) fn settle(shared: &Shared, summaries: &mut Vec<RunSummary>) {
  the_runs::claims::merge(summaries, &shared.claims.listed(), now_unix_ms());
  foreign(shared, summaries);
}

/// Marks foreign every summary keyed by a numerics epoch other than the host's, when the host named one.
pub(crate) fn foreign(shared: &Shared, summaries: &mut [RunSummary]) {
  if let Some(epoch) = &shared.host.numerics {
    the_runs::list::mark_foreign(summaries, epoch);
  }
}

/// A run's state as the API writes it.
pub(super) fn state_name(state: State) -> String {
  serde_json::to_value(state)
    .ok()
    .and_then(|value| value.as_str().map(str::to_owned))
    .unwrap_or_default()
}

/// The plan `plan` names: a pin name (with or without `plan.`), a key, or a unique prefix of a pinned plan's key, as
/// [`the_runs::list::plan_key`] finds it.
///
/// # Errors
///
/// [`ApiError::NotFound`] when nothing or several plans answer, and the store's errors.
pub(super) fn plan_key(store: &Store, plan: &str) -> Result<Key, DashError> {
  match the_runs::list::plan_key(store, plan) {
    Ok(key) => Ok(key),
    Err(RunsError::UnknownRun { .. }) => Err(ApiError::NotFound(format!("no plan is known as `{plan}`")).into()),
    Err(RunsError::AmbiguousRun { .. }) => Err(ApiError::NotFound(format!("`{plan}` names several plans")).into()),
    Err(RunsError::Store(error)) => Err(error.into()),
    Err(error) => Err(error.into()),
  }
}

// The store's wall clock, under the name the rest of the crate reaches it by (`crate::api::now_unix_ms`).
pub(crate) use the_store::now_unix_ms;

/// The reply of `GET /api/runs`.
#[derive(Debug, Serialize)]
struct RunsReply {
  /// The runs.
  runs: Vec<Row>,
}

/// The reply of `GET /api/runs/{id}`.
#[derive(Debug, Serialize)]
struct RunReply {
  /// The summary.
  run: Row,
  /// The record's card, once there is a record.
  card: Option<Document>,
  /// The newest attempt's `open.json`, while there is a live folder.
  open: Option<Document>,
  /// What the live folder says.
  observed: Option<serde_json::Value>,
  /// Every state the run published.
  states: Vec<StateRow>,
  /// The chain's links.
  segments: Vec<serde_json::Value>,
  /// The run's pins.
  pins: Vec<serde_json::Value>,
  /// Whether control is on, and what a resume would do.
  control: serde_json::Value,
}

/// The reply of `GET /api/runs/{id}/cards`.
#[derive(Debug, Serialize)]
struct CardsReply {
  /// The run.
  run: Key,
  /// Its score events.
  cards: Vec<CardRow>,
}

/// The reply of `GET /api/runs/{id}/events`.
#[derive(Debug, Serialize)]
struct EventsReply {
  /// The run.
  run: Key,
  /// The lines.
  lines: Vec<EventRow>,
  /// The `seq` to ask after for the next page; `None` on the last.
  next: Option<u64>,
}

/// A JSON file kept as its bytes, with its source.
#[derive(Debug, Serialize)]
struct Document {
  /// Where it was read.
  source: Source,
  /// Its bytes.
  json: Box<RawValue>,
}

/// One state a run published, as its `state` line says.
#[derive(Debug, Serialize)]
struct StateRow {
  /// The line's `seq`.
  seq: u64,
  /// The state's key.
  state: Key,
  /// Its output hash.
  output: Key,
  /// The unit it holds.
  unit: u64,
  /// Its part.
  part: the_runs::artifacts::StatePart,
  /// Its size.
  bytes: u64,
  /// Why it was published.
  why: the_runs::event::Why,
  /// Done again later.
  lost: bool,
  /// Where the line was read.
  source: Source,
}

/// `GET /api/runs/{id}`: the summary, the record's card or `open.json`, the heartbeat, the states, the segments, the
/// pins, and what a resume would do.
pub(super) fn run(shared: &Shared, id: &str) -> Result<Response, DashError> {
  let store = &shared.store;
  let reader = the_runs::open(store, id)?;
  let run = *reader.run();

  let mut summary = the_runs::list::summary(store, &run)?.unwrap_or_else(|| RunSummary::bare(run, State::Pending));
  foreign(shared, std::slice::from_mut(&mut summary));
  let state = summary.state;
  let row = Row::of(store, summary)?;

  let card = match reader.record() {
    Some(record) => store
      .get(record)?
      .map(|artifact| document(&artifact, "card.json"))
      .transpose()?,
    None => None,
  };
  let dir = live::folder(store, &run)?;
  let open = read_raw(&dir.join("open.json"))?.map(|json| Document {
    source: Source::journal(run),
    json,
  });

  let states: Vec<StateRow> = reader
    .lines()
    .iter()
    .filter_map(|line| match &line.line.event {
      Event::State {
        state,
        output,
        unit,
        part,
        bytes,
        why,
        ..
      } => Some(StateRow {
        seq: line.line.seq,
        state: *state,
        output: *output,
        unit: *unit,
        part: *part,
        bytes: *bytes,
        why: *why,
        lost: line.lost,
        source: Source::of_line(&run, line.source, line.line.seq),
      }),
      _ => None,
    })
    .collect();

  let observed = reader.observed().map(|observed| {
    serde_json::json!({
      "live": observed.live,
      "state": observed.state,
      "status": observed.status,
      "holder": observed.holder,
      "source": Source::journal(run),
    })
  });
  let claimed = shared.claims.holds(&run);

  ok(&RunReply {
    run: row,
    card,
    open,
    observed,
    states,
    segments: segments(&reader),
    pins: pins(store, &run)?,
    control: serde_json::json!({ "on": shared.guard.control(), "resume": crate::control::resume_by(state, claimed) }),
  })
}

/// The links of a run's chain, each its own source.
pub(super) fn segments(reader: &RunReader) -> Vec<serde_json::Value> {
  reader
    .chain()
    .links
    .iter()
    .map(|link| {
      serde_json::json!({
        "ordinal": link.ordinal,
        "key": link.key,
        "output": link.output,
        "held": format!("{:?}", link.held).to_lowercase(),
        "segment": link.segment,
        "source": Source::artifact(link.key),
      })
    })
    .collect()
}

/// The pins of `run`, each the artifact it names.
pub(super) fn pins(store: &Store, run: &Key) -> Result<Vec<serde_json::Value>, DashError> {
  Ok(
    the_runs::pins::of_run(&store.without_tier(), run)?
      .into_iter()
      .map(|(name, key)| serde_json::json!({ "name": name, "key": key, "source": Source::artifact(key) }))
      .collect(),
  )
}

/// The JSON file `name` of `artifact`, kept as its bytes.
fn document(artifact: &Artifact, name: &str) -> Result<Document, DashError> {
  let path = artifact.path(name)?;
  let json = read_raw(&path)?.ok_or_else(|| ApiError::NotFound(format!("{} holds no {name}", artifact.key())))?;

  Ok(Document {
    source: Source::artifact(artifact.key()),
    json,
  })
}

/// A JSON file as its bytes; `None` when it does not exist.
fn read_raw(path: &std::path::Path) -> Result<Option<Box<RawValue>>, DashError> {
  let text = match std::fs::read_to_string(path) {
    Ok(text) => text,
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
    Err(error) => return Err(ApiError::NotFound(format!("{} does not read: {error}", path.display())).into()),
  };

  RawValue::from_string(text)
    .map(Some)
    .map_err(|error| ApiError::NotFound(format!("{} is not JSON: {error}", path.display())).into())
}

/// One score event, its card byte for byte.
#[derive(Debug, Serialize)]
struct CardRow {
  /// The line's `seq`.
  seq: u64,
  /// Units done.
  u: u64,
  /// Unix seconds.
  t: f64,
  /// What was scored.
  label: String,
  /// Why it was computed.
  purpose: Purpose,
  /// The scorecard artifact's key.
  scorecard: Key,
  /// Done again later.
  lost: bool,
  /// Where the line was read.
  source: Source,
  /// Verdict's JSON, as it was written.
  card: Box<RawValue>,
}

/// `GET /api/runs/{id}/cards?purpose=&label=`: the run's score events, cards byte for byte.
pub(super) fn cards(shared: &Shared, id: &str, request: &Request) -> Result<Response, DashError> {
  let reader = the_runs::open(&shared.store, id)?;
  let run = *reader.run();
  let purpose = request.param("purpose").filter(|value| !value.is_empty());
  let label = request.param("label").filter(|value| !value.is_empty());

  let cards: Vec<CardRow> = reader
    .lines()
    .iter()
    .filter_map(|line| match &line.line.event {
      Event::Score {
        purpose: kind,
        label: scored,
        scorecard,
        card,
        ..
      } => {
        let purpose_ok = purpose.is_none_or(|wanted| serde_json::to_value(kind).is_ok_and(|kind| kind == wanted));
        let label_ok = label.is_none_or(|wanted| wanted == scored);

        (purpose_ok && label_ok).then(|| CardRow {
          seq: line.line.seq,
          u: line.line.u,
          t: line.line.t,
          label: scored.clone(),
          purpose: *kind,
          scorecard: *scorecard,
          lost: line.lost,
          source: Source::of_line(&run, line.source, line.line.seq),
          card: card.clone(),
        })
      }
      _ => None,
    })
    .collect();

  ok(&CardsReply { run, cards })
}

/// One line as an events reply sends it.
#[derive(Debug, Serialize)]
struct EventRow {
  /// The line's `seq`.
  seq: u64,
  /// The attempt that wrote it.
  attempt: u32,
  /// Done again later.
  lost: bool,
  /// Where it was read.
  source: Source,
  /// The line as the journal holds it.
  line: Box<RawValue>,
}

/// `GET /api/runs/{id}/events?after=SEQ&kinds=`: lines after `after`, of the kinds named, a page at a time.
pub(super) fn events(shared: &Shared, id: &str, request: &Request) -> Result<Response, DashError> {
  let reader = the_runs::open(&shared.store, id)?;
  let run = *reader.run();
  let after = request
    .param("after")
    .map(str::parse::<u64>)
    .transpose()
    .map_err(|_| DashError::from(ApiError::BadRequest("the parameter `after` is not a number".to_owned())))?;
  let kinds = list_param(request, "kinds");

  let mut rows = Vec::new();
  let mut next = None;

  for line in reader.lines() {
    if after.is_some_and(|after| line.line.seq <= after)
      || (!kinds.is_empty() && !kinds.contains(&line.line.event.kind()))
    {
      continue;
    }

    if rows.len() == EVENTS_PAGE {
      next = rows.last().map(|row: &EventRow| row.seq);
      break;
    }

    rows.push(EventRow {
      seq: line.line.seq,
      attempt: line.attempt,
      lost: line.lost,
      source: Source::of_line(&run, line.source, line.line.seq),
      line: encoded(&line.line)?,
    });
  }

  ok(&EventsReply { run, lines: rows, next })
}

/// A line as the journal writes it, without its newline.
///
/// # Errors
///
/// The errors of [`the_runs::event::Line::encode`].
pub(crate) fn encoded(line: &the_runs::event::Line) -> Result<Box<RawValue>, DashError> {
  let mut bytes = line.encode()?;
  bytes.pop();

  let text = String::from_utf8(bytes).map_err(|error| ApiError::NotFound(format!("a line is not UTF-8: {error}")))?;

  RawValue::from_string(text).map_err(|error| ApiError::NotFound(format!("a line is not JSON: {error}")).into())
}

/// The `px` of a request, within the server's bound.
///
/// # Errors
///
/// [`ApiError::BadRequest`] when it is not a number.
pub(super) fn px(shared: &Shared, request: &Request) -> Result<usize, DashError> {
  let px = number_param(request, "px", 900)?;

  Ok(usize::try_from(px).unwrap_or(usize::MAX).clamp(1, shared.limits.px))
}
