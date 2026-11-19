//! The comparison endpoints. None computes a difference or a summary of its own: `/api/diff` asks
//! `the_runs::diff::paths`, `/api/pair` asks Verdict for the paired interval of two cards' per-query columns, and
//! `/api/matrix` takes its cells from `the_runs::plan::cells` and its summary row from
//! `the_verdict::loso::plan_summary`.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use the_runs::event::Event;
use the_runs::pins::Pin;
use the_store::{Cancel, Key, Store};
use the_verdict::{Bootstrap, Interval, MetricName, PlanCell, Scorecard};

use super::report::read_report;
use super::runs::plan_key;
use super::sourced::Source;
use super::{ApiError, list_param, ok, required};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// The fewest and most runs one comparison takes.
const COMPARED: std::ops::RangeInclusive<usize> = 2..=8;

/// `GET /api/diff?runs=a,b,c`: one row per recipe path at which any run differs, with each run's value there.
pub(super) fn diff(shared: &Shared, request: &Request) -> Result<Response, DashError> {
  let ids = list_param(request, "runs");

  if !COMPARED.contains(&ids.len()) {
    return Err(ApiError::BadRequest("compare two to eight runs".to_owned()).into());
  }

  // One reader per run: a comparison is a handful of runs, opened when the page asks.
  let recipes = ids
    .iter()
    .map(|id| recipe_of(&shared.store, id))
    .collect::<Result<Vec<_>, _>>()?;

  let base = &recipes[0].1;
  let paths: BTreeSet<String> = recipes[1..]
    .iter()
    .flat_map(|(_, recipe, _)| the_runs::diff::paths(base, recipe))
    .map(|difference| difference.path)
    .collect();

  let rows: Vec<serde_json::Value> = paths
    .iter()
    .map(|path| {
      let values: Vec<serde_json::Value> = recipes
        .iter()
        .map(|(_, recipe, _)| recipe.pointer(path).cloned().unwrap_or(serde_json::Value::Null))
        .collect();

      serde_json::json!({ "path": path, "values": values })
    })
    .collect();
  let runs: Vec<serde_json::Value> = recipes
    .iter()
    .map(|(run, _, source)| serde_json::json!({ "run": run, "source": source }))
    .collect();

  ok(&serde_json::json!({ "runs": runs, "rows": rows }))
}

/// A run's keyed recipe and where it was read: the record's card, else the live folder's `open.json`, else the
/// stream's `open` line.
fn recipe_of(store: &Store, id: &str) -> Result<(Key, serde_json::Value, Source), DashError> {
  let reader = the_runs::open(store, id)?;
  let run = *reader.run();

  if let Some(record) = reader.record()
    && let Some(artifact) = store.get(record)?
    && let Ok(text) = std::fs::read_to_string(artifact.path("card.json")?)
    && let Ok(card) = serde_json::from_str::<serde_json::Value>(&text)
    && let Some(recipe) = card.get("recipe")
  {
    return Ok((run, recipe.clone(), Source::artifact(*record)));
  }

  if let Some(open) = the_runs::live::read_open(&the_runs::live::folder(store, &run)?)? {
    return Ok((run, open.recipe, Source::journal(run)));
  }

  reader
    .lines()
    .iter()
    .rev()
    .find_map(|line| match &line.line.event {
      Event::Open(open) => Some((
        run,
        open.recipe.clone(),
        Source::of_line(&run, line.source, line.line.seq),
      )),
      _ => None,
    })
    .ok_or_else(|| ApiError::NotFound(format!("run {run} names no recipe")).into())
}

/// The metric a request names: `top-K`, `mrr` or `rank_percentile`.
///
/// # Errors
///
/// [`ApiError::BadRequest`] for any other name.
fn metric_name(text: &str) -> Result<MetricName, DashError> {
  let lower = text.to_lowercase().replace(['_', ' '], "-");

  match lower.as_str() {
    "mrr" => Ok(MetricName::Mrr),
    "rank-percentile" => Ok(MetricName::RankPercentile),
    other => other
      .strip_prefix("top-")
      .and_then(|k| k.parse().ok())
      .map(MetricName::Top)
      .ok_or_else(|| ApiError::BadRequest(format!("`{text}` is not top-K, mrr or rank_percentile")).into()),
  }
}

/// A card a comparison reads: Verdict's card, as read and as bytes, where it was read, and its scorecard's key.
struct Read {
  /// The card.
  card: Scorecard,
  /// The card as Verdict wrote it.
  raw: Box<RawValue>,
  /// Where it was read.
  source: Source,
  /// The scorecard artifact's key.
  scorecard: Key,
}

/// The card of `label` of run `id`: its newest validation score, or with `held_out` its report's card.
fn card_of(store: &Store, id: &str, label: &str, held_out: bool) -> Result<Read, DashError> {
  if held_out {
    let run = the_runs::list::resolve(store, id)?;
    let report = store
      .without_tier()
      .pinned(&Pin::Report.name(&run))?
      .ok_or_else(|| ApiError::NotFound(format!("run {run} has no held-out report")))?;
    let (scorecard, card) = report_card(store, &report, label)?
      .ok_or_else(|| ApiError::NotFound(format!("the report of run {run} has no card `{label}`")))?;

    return Ok(Read {
      card: parse_card(card.get())?,
      raw: card,
      source: Source::artifact(report),
      scorecard,
    });
  }

  let reader = the_runs::open(store, id)?;
  let run = *reader.run();

  reader
    .lines()
    .iter()
    .rev()
    .filter(|line| !line.lost)
    .find_map(|line| match &line.line.event {
      Event::Score {
        label: scored,
        scorecard,
        card,
        ..
      } if scored == label => Some((line, *scorecard, card)),
      _ => None,
    })
    .map_or_else(
      || Err(ApiError::NotFound(format!("run {run} has no score `{label}`")).into()),
      |(line, scorecard, card)| {
        Ok(Read {
          card: parse_card(card.get())?,
          raw: card.clone(),
          source: Source::of_line(&run, line.source, line.line.seq),
          scorecard,
        })
      },
    )
}

/// A card read as Verdict's type.
fn parse_card(text: &str) -> Result<Scorecard, DashError> {
  serde_json::from_str(text).map_err(|error| ApiError::NotFound(format!("a card does not read: {error}")).into())
}

/// The card of `label` in the report `report`, with its scorecard key; `None` when the report has none.
fn report_card(store: &Store, report: &Key, label: &str) -> Result<Option<(Key, Box<RawValue>)>, DashError> {
  let Some(file) = read_report(store, report)? else {
    return Ok(None);
  };

  Ok(
    file
      .cards
      .into_iter()
      .find(|(name, _)| name == label)
      .map(|(_, card)| (card.key, card.card)),
  )
}

/// One side of a pair: its run, the metric whole as Verdict wrote it (value, chance level and basis), where the card
/// was read, and its scorecard.
#[derive(Debug, Serialize)]
struct Side {
  /// The run as asked for.
  run: String,
  /// Where the card was read.
  source: Source,
  /// The scorecard artifact's key.
  scorecard: Key,
  /// The metric, byte for byte.
  metric: Box<RawValue>,
  /// The gallery key the metric was scored on, which decides whether two sides compare.
  #[serde(skip)]
  gallery_key: String,
}

/// The paired difference of two sides: Verdict's interval and the two scorecards its per-query columns came from.
#[derive(Debug, Serialize)]
struct Difference {
  /// The interval.
  #[serde(flatten)]
  interval: Interval,
  /// The scorecards of the two sides, in order.
  source: Source,
}

/// `GET /api/pair?a=&b=&label=&metric=&role=`: Verdict's paired bootstrap interval of the per-query difference of
/// two runs' cards, or why they are not comparable.
pub(super) fn pair(shared: &Shared, request: &Request) -> Result<Response, DashError> {
  let (a, b, label) = (
    required(request, "a")?,
    required(request, "b")?,
    required(request, "label")?,
  );
  let name = metric_name(request.param("metric").unwrap_or("rank_percentile"))?;
  let held_out = request.param("role") == Some("held_out");

  let left = card_of(&shared.store, a, label, held_out)?;
  let right = card_of(&shared.store, b, label, held_out)?;
  let side = |run: &str, read: &Read| -> Result<Side, DashError> {
    let (metric, gallery_key) =
      metric_in(&read.raw, name).ok_or_else(|| ApiError::NotFound(format!("the card of {run} has no {name}")))?;

    Ok(Side {
      run: run.to_owned(),
      source: read.source,
      scorecard: read.scorecard,
      metric,
      gallery_key,
    })
  };
  let sides = (side(a, &left)?, side(b, &right)?);

  let refused = if sides.0.gallery_key != sides.1.gallery_key {
    Some("different galleries: not comparable")
  } else if left.card.per_query.rows != right.card.per_query.rows {
    Some("different queries: not comparable")
  } else {
    None
  };

  if let Some(reason) = refused {
    return ok(
      &serde_json::json!({ "comparable": false, "reason": reason, "metric": name.to_string(),
      "label": label, "a": sides.0, "b": sides.1 }),
    );
  }

  let bootstrap = Bootstrap::default();
  let difference = Difference {
    interval: the_verdict::paired_bootstrap_ci(column(&left.card, name)?, column(&right.card, name)?, &bootstrap)?,
    source: Source::scorecards(left.scorecard, right.scorecard),
  };

  ok(
    &serde_json::json!({ "comparable": true, "metric": name.to_string(), "label": label, "a": sides.0,
    "b": sides.1, "difference": difference, "bootstrap": bootstrap }),
  )
}

/// The per-query column of `name` on `card`.
fn column(card: &Scorecard, name: MetricName) -> Result<&[f64], DashError> {
  let per_query = &card.per_query;

  match name {
    MetricName::RankPercentile => Ok(&per_query.rank_percentile),
    MetricName::Mrr => Ok(&per_query.reciprocal),
    MetricName::Top(k) => per_query
      .ks
      .iter()
      .position(|cut| *cut == k)
      .and_then(|at| per_query.hit_at.get(at))
      .map(Vec::as_slice)
      .ok_or_else(|| ApiError::NotFound(format!("the card has no per-query column for top-{k}")).into()),
  }
}

/// A metric's name and gallery key, read from its JSON.
#[derive(Deserialize)]
struct Named {
  /// The metric.
  name: MetricName,
  /// Its basis, of which the gallery key is read.
  basis: GalleryKey,
}

/// The gallery key of a basis.
#[derive(Deserialize)]
struct GalleryKey {
  /// The key.
  gallery_key: String,
}

/// The metrics of a card, each kept as bytes.
#[derive(Deserialize)]
struct Metrics {
  /// The metrics.
  #[serde(default)]
  metrics: Vec<Box<RawValue>>,
}

/// The metric `name` of a card, as bytes, with its gallery key.
fn metric_in(card: &RawValue, name: MetricName) -> Option<(Box<RawValue>, String)> {
  let metrics: Metrics = serde_json::from_str(card.get()).ok()?;

  metrics.metrics.into_iter().find_map(|metric| {
    let named: Named = serde_json::from_str(metric.get()).ok()?;

    (named.name == name).then_some((metric, named.basis.gallery_key))
  })
}

/// One cell of a matrix as the reply sends it.
#[derive(Debug, Serialize)]
struct CellRow {
  /// The arm.
  arm: String,
  /// The seed.
  seed: u64,
  /// The held-out subject.
  held_out: String,
  /// The run.
  run: Key,
  /// Its state.
  state: the_runs::list::State,
  /// Its report.
  report: Option<Key>,
  /// The chosen metric, whole, for the chosen role.
  metric: Option<Box<RawValue>>,
  /// The gallery key it was scored on.
  gallery_key: Option<String>,
  /// Where the metric was read.
  source: Option<Source>,
}

/// `GET /api/matrix?plan=&label=&metric=&role=`: a plan's cells with their runs' states and the chosen metric, and
/// Verdict's summary row.
pub(super) fn matrix(shared: &Shared, request: &Request) -> Result<Response, DashError> {
  let store = &shared.store;
  let plan = plan_key(store, required(request, "plan")?)?;
  let file = the_runs::plan::read(store, &plan)?;
  let cells = the_runs::plan::cells(store, &plan)?;
  let mut summaries = the_runs::list::plan(store, &file.runs)?;
  super::runs::foreign(shared, &mut summaries);
  let name = metric_name(request.param("metric").unwrap_or("rank_percentile"))?;
  let held_out = request.param("role") == Some("held_out");

  // One report read per cell that has one: a plan is tens of runs. Every report's labels are known before a cell
  // picks one, so every cell and the summary row show the same gallery.
  let mut labels = BTreeSet::new();
  let mut reports = Vec::with_capacity(cells.len());

  for cell in &cells {
    let report = match cell.report {
      Some(report) => read_report(store, &report)?,
      None => None,
    };
    labels.extend(report.iter().flat_map(|report| report.cards.keys().cloned()));

    // A validation cell shows its run's selection: of its report only the labels are needed.
    reports.push(report.filter(|_| held_out));
  }

  let label = request
    .param("label")
    .map(str::to_owned)
    .or_else(|| labels.first().cloned());
  let mut rows = Vec::with_capacity(cells.len());

  for ((cell, summary), report) in cells.iter().zip(&summaries).zip(reports) {
    let (metric, source) = if held_out {
      let found = report
        .and_then(|mut report| label.as_ref().and_then(|label| report.cards.remove(label)))
        .and_then(|card| metric_in(&card.card, name));

      (found, cell.report.map(Source::artifact))
    } else {
      let found = summary.selection.as_ref().and_then(|selection| {
        let named: Named = serde_json::from_str(selection.get()).ok()?;
        (named.name == name).then(|| (selection.clone(), named.basis.gallery_key))
      });

      (found, Some(Source::artifact(cell.run)))
    };

    rows.push(CellRow {
      arm: cell.arm.clone(),
      seed: cell.seed,
      held_out: cell.held_out.clone(),
      run: cell.run,
      state: summary.state,
      report: cell.report,
      gallery_key: metric.as_ref().map(|(_, key)| key.clone()),
      source: metric.as_ref().and(source),
      metric: metric.map(|(metric, _)| metric),
    });
  }

  let summary = match &label {
    Some(label) => {
      let plan_cells: Vec<PlanCell> = cells
        .iter()
        .map(|cell| PlanCell {
          arm: cell.arm.clone(),
          seed: cell.seed,
          held_out: cell.held_out.clone(),
          report: cell.report,
        })
        .collect();

      Some(the_verdict::plan_summary(store, &plan_cells, label, &Cancel::new())?)
    }
    None => None,
  };

  ok(&MatrixReply {
    plan,
    experiment: file.experiment,
    dataset: file.dataset,
    protocol: file.protocol,
    label,
    labels: labels.into_iter().collect(),
    metric: name.to_string(),
    role: if held_out { "held_out" } else { "validation" },
    cells: rows,
    summary: summary.map(|summary| serde_json::json!({ "summary": summary, "source": Source::artifact(plan) })),
  })
}

/// The reply of `GET /api/matrix`.
#[derive(Debug, Serialize)]
struct MatrixReply {
  /// The plan.
  plan: Key,
  /// Its experiment.
  experiment: String,
  /// Its dataset.
  dataset: String,
  /// Its protocol.
  protocol: String,
  /// The gallery label of the summary row.
  label: Option<String>,
  /// Every label the reports hold.
  labels: Vec<String>,
  /// The chosen metric.
  metric: String,
  /// The chosen role.
  role: &'static str,
  /// The cells, in plan order.
  cells: Vec<CellRow>,
  /// Verdict's summary row, with the plan it was read for.
  summary: Option<serde_json::Value>,
}
