//! A run's score cards and its events, each a page at a time, from the run's view.

use serde::Serialize;
use serde_json::value::RawValue;
use the_runs::event::{Event, Purpose};
use the_store::Key;

use super::super::columns::{RunColumns, ViewLine};
use super::super::serve::ViewRoute;
use super::super::sourced::Source;
use super::super::view::Needs;
use super::super::{ApiError, list_param, ok};
use super::EVENTS_PAGE;
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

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

/// One score event, its card byte for byte.
#[derive(Debug, Serialize)]
pub(crate) struct CardRow {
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

/// `GET /api/runs/{id}/cards?purpose=&label=`: the run's score events, cards byte for byte, from its view.
pub(crate) struct CardsRoute {
  /// The run as asked for.
  id: String,
  /// The purpose asked for.
  purpose: Option<String>,
  /// The label asked for.
  label: Option<String>,
}

impl CardsRoute {
  /// The route of run `id`'s cards, as `request` filters them.
  pub(crate) fn new(id: &str, request: &Request) -> Self {
    let param = |name: &str| request.param(name).filter(|value| !value.is_empty()).map(str::to_owned);

    Self {
      id: id.to_owned(),
      purpose: param("purpose"),
      label: param("label"),
    }
  }
}

impl ViewRoute for CardsRoute {
  type Picked = Vec<CardRow>;

  fn needs(&self) -> Needs {
    Needs::Lines
  }

  fn ids(&self) -> Vec<String> {
    vec![self.id.clone()]
  }

  fn pick(&self, _: &Shared, run: &Key, view: &RunColumns) -> Result<Vec<CardRow>, DashError> {
    let (purpose, label) = (self.purpose.as_deref(), self.label.as_deref());

    Ok(
      view
        .lines()
        .iter()
        .map(|line| &line.line)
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
              source: Source::of_line(run, line.source, line.line.seq),
              card: card.clone(),
            })
          }
          _ => None,
        })
        .collect(),
    )
  }

  fn answer(&self, _: &Shared, picked: Vec<(Key, Vec<CardRow>)>) -> Result<Response, DashError> {
    let (run, cards) = picked
      .into_iter()
      .next()
      .ok_or_else(|| ApiError::NotFound(self.id.clone()))?;

    ok(&CardsReply { run, cards })
  }
}

/// One line as an events reply sends it.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct EventRow {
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

/// `GET /api/runs/{id}/events?after=SEQ&kinds=`: lines after `after`, of the kinds named, a page at a time, from the
/// run's view.
pub(crate) struct EventsRoute {
  /// The run as asked for.
  id: String,
  /// The `seq` to send lines after; `None` from the first.
  after: Option<u64>,
  /// The kinds asked for; empty for every kind.
  kinds: Vec<String>,
}

impl EventsRoute {
  /// The route of run `id`'s events, as `request` pages and filters them.
  ///
  /// # Errors
  ///
  /// [`ApiError::BadRequest`] when `after` is not a number.
  pub(crate) fn new(id: &str, request: &Request) -> Result<Self, DashError> {
    let after = request
      .param("after")
      .map(str::parse::<u64>)
      .transpose()
      .map_err(|_| DashError::from(ApiError::BadRequest("the parameter `after` is not a number".to_owned())))?;

    Ok(Self {
      id: id.to_owned(),
      after,
      kinds: list_param(request, "kinds").into_iter().map(str::to_owned).collect(),
    })
  }

  /// The rows of `lines` this route sends, and the `seq` to ask after for the next page.
  pub(crate) fn page<'a>(&self, run: &Key, lines: impl Iterator<Item = &'a ViewLine>) -> (Vec<EventRow>, Option<u64>) {
    self.page_up_to(run, lines, EVENTS_PAGE)
  }

  /// [`EventsRoute::page`] with pages of `limit` lines.
  pub(crate) fn page_up_to<'a>(
    &self,
    run: &Key,
    lines: impl Iterator<Item = &'a ViewLine>,
    limit: usize,
  ) -> (Vec<EventRow>, Option<u64>) {
    let mut rows = Vec::new();
    let mut next = None;

    for line in lines {
      let read = &line.line;

      if self.after.is_some_and(|after| read.line.seq <= after)
        || (!self.kinds.is_empty() && !self.kinds.iter().any(|kind| kind == read.line.event.kind().name()))
      {
        continue;
      }

      if rows.len() == limit {
        next = rows.last().map(|row: &EventRow| row.seq);
        break;
      }

      rows.push(EventRow {
        seq: read.line.seq,
        attempt: read.attempt,
        lost: read.lost,
        source: Source::of_line(run, read.source, read.line.seq),
        line: line.text.clone(),
      });
    }

    (rows, next)
  }

  /// The route of run `id`'s lines of `kinds`, from the first.
  pub(crate) fn of_kinds(id: &str, kinds: &[&str]) -> Self {
    Self {
      id: id.to_owned(),
      after: None,
      kinds: kinds.iter().map(|kind| (*kind).to_owned()).collect(),
    }
  }
}

impl ViewRoute for EventsRoute {
  type Picked = (Vec<EventRow>, Option<u64>);

  fn needs(&self) -> Needs {
    Needs::Lines
  }

  fn ids(&self) -> Vec<String> {
    vec![self.id.clone()]
  }

  fn pick(&self, _: &Shared, run: &Key, view: &RunColumns) -> Result<Self::Picked, DashError> {
    Ok(self.page(run, view.lines().iter()))
  }

  fn answer(&self, _: &Shared, picked: Vec<(Key, Self::Picked)>) -> Result<Response, DashError> {
    let (run, (lines, next)) = picked
      .into_iter()
      .next()
      .ok_or_else(|| ApiError::NotFound(self.id.clone()))?;

    ok(&EventsReply { run, lines, next })
  }
}
