//! The comparison endpoints. None computes a difference or a summary of its own: `/api/diff` asks
//! `the_runs::diff::paths`, `/api/pair` asks Verdict for the paired interval of two cards' per-query columns, and
//! `/api/matrix` takes its cells from `the_runs::plan::cells` and its summary row from
//! `the_verdict::loso::plan_summary`.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use the_runs::event::Event;
use the_runs::pins::Pin;
use the_store::{Closed, Key, Store};
use the_verdict::{Bootstrap, Interval, MetricName, Scorecard};

use super::columns::RunColumns;
use super::report::read_report;
use super::serve::ViewRoute;
use super::sourced::Source;
use super::view::Needs;
use super::{ApiError, list_param, ok, required};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

mod matrix;

pub(super) use matrix::{matrix, matrix_async};

/// Which cards a comparison reads, as the `role` parameter of `/api/pair` and `/api/matrix` names them: each run's
/// validation cards, or its held-out report.
///
/// # Examples
///
/// Crate-private: the API test `matrix_reads_each_report_once` asks `/api/matrix` for both names, and the snapshot
/// asks `/api/pair` for both.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Closed)]
#[serde(rename_all = "snake_case")]
pub(crate) enum ScoreRole {
  /// The validation cards of each run's view; also what an absent or unknown `role` asks for.
  #[default]
  Validation,
  /// The held-out cards of each run's report.
  HeldOut,
}

impl ScoreRole {
  /// The role `request`'s `role` parameter names: `held_out`, or validation for anything else.
  fn of(request: &Request) -> Self {
    request.param("role").and_then(Self::from_name).unwrap_or_default()
  }
}

/// The fewest and most runs one comparison takes.
const COMPARED: std::ops::RangeInclusive<usize> = 2..=8;

/// `GET /api/diff?runs=a,b,c`: one row per recipe path at which any run differs, with each run's value there.
pub(crate) struct DiffRoute {
  /// The runs as asked for.
  ids: Vec<String>,
}

impl DiffRoute {
  /// The route of the runs `request` names.
  ///
  /// # Errors
  ///
  /// [`ApiError::BadRequest`] for fewer than two runs or more than eight.
  pub(crate) fn new(request: &Request) -> Result<Self, DashError> {
    let ids = list_param(request, "runs");

    if !COMPARED.contains(&ids.len()) {
      return Err(ApiError::BadRequest("compare two to eight runs".to_owned()).into());
    }

    Ok(Self {
      ids: ids.into_iter().map(str::to_owned).collect(),
    })
  }
}

/// What a comparison takes of a run's view to find its recipe: its record, and its newest `open` line's recipe.
pub(crate) struct Recipes {
  /// The record, once there is one.
  record: Option<Key>,
  /// The newest `open` line's recipe and where it was read.
  opened: Option<(serde_json::Value, Source)>,
}

impl ViewRoute for DiffRoute {
  type Picked = Recipes;

  fn needs(&self) -> Needs {
    Needs::Lines
  }

  fn ids(&self) -> Vec<String> {
    self.ids.clone()
  }

  fn pick(&self, _: &Shared, run: &Key, view: &RunColumns) -> Result<Recipes, DashError> {
    Ok(recipes(run, view))
  }

  fn answer(&self, shared: &Shared, picked: Vec<(Key, Recipes)>) -> Result<Response, DashError> {
    let recipes = picked
      .into_iter()
      .map(|(run, recipes)| recipe_of(&shared.store, run, recipes))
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
}

/// What a comparison reads of `run`'s view to find its recipe.
fn recipes(run: &Key, view: &RunColumns) -> Recipes {
  let opened = view.lines().iter().rev().find_map(|line| match &line.line.line.event {
    Event::Open(open) => Some((
      open.recipe.clone(),
      Source::of_line(run, line.line.source, line.line.line.seq),
    )),
    _ => None,
  });

  Recipes {
    record: view.record().copied(),
    opened,
  }
}

/// A run's keyed recipe and where it was read: the record's card, else the live folder's `open.json`, else the
/// stream's `open` line.
fn recipe_of(store: &Store, run: Key, recipes: Recipes) -> Result<(Key, serde_json::Value, Source), DashError> {
  if let Some(record) = &recipes.record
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

  recipes
    .opened
    .map(|(recipe, source)| (run, recipe, source))
    .ok_or_else(|| ApiError::NotFound(format!("run {run} names no recipe")).into())
}

/// The metric a request names: `top-K`, `mrr` or `rank_percentile`.
///
/// # Errors
///
/// [`ApiError::BadRequest`] for any other name.
pub(super) fn metric_name(text: &str) -> Result<MetricName, DashError> {
  // Case, spaces and either separator are forgiven; the canonical name is Verdict's.
  let lower = text.to_lowercase().replace(['-', ' '], "_");
  let canonical = match lower.strip_prefix("top_") {
    Some(k) => format!("top-{k}"),
    None => lower,
  };

  canonical
    .parse()
    .map_err(|_| ApiError::BadRequest(format!("`{text}` is not top-K, mrr or rank_percentile")).into())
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

/// The card of `label` in run `id`'s report.
fn held_out_card(store: &Store, id: &str, label: &str) -> Result<Read, DashError> {
  let run = the_runs::list::resolve(store, id)?;
  let report = store
    .without_tier()
    .pinned(&Pin::Report.name(&run))?
    .ok_or_else(|| ApiError::NotFound(format!("run {run} has no held-out report")))?;
  let (scorecard, card) = report_card(store, &report, label)?
    .ok_or_else(|| ApiError::NotFound(format!("the report of run {run} has no card `{label}`")))?;

  Ok(Read {
    card: parse_card(card.get())?,
    raw: card,
    source: Source::artifact(report),
    scorecard,
  })
}

/// What a pair takes of a run's view: its newest validation score of the label, as the card's bytes, where it was
/// read, and its scorecard.
type Scored = Option<(Box<RawValue>, Source, Key)>;

/// The newest score of `label` in `run`'s view that no later attempt did again.
fn scored(run: &Key, view: &RunColumns, label: &str) -> Scored {
  view
    .lines()
    .iter()
    .rev()
    .map(|line| &line.line)
    .filter(|line| !line.lost)
    .find_map(|line| match &line.line.event {
      Event::Score {
        label: scored,
        scorecard,
        card,
        ..
      } if scored == label => Some((
        card.clone(),
        Source::of_line(run, line.source, line.line.seq),
        *scorecard,
      )),
      _ => None,
    })
}

/// The card of `scored` for `run`, or why it has none.
fn card_of(run: &Key, label: &str, scored: Scored) -> Result<Read, DashError> {
  let (raw, source, scorecard) =
    scored.ok_or_else(|| DashError::from(ApiError::NotFound(format!("run {run} has no score `{label}`"))))?;

  Ok(Read {
    card: parse_card(raw.get())?,
    raw,
    source,
    scorecard,
  })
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
/// two runs' cards, or why they are not comparable. A validation card comes from each run's view; a held-out one
/// from its report.
pub(crate) struct PairRoute {
  /// The two runs as asked for.
  sides: [String; 2],
  /// The gallery label.
  label: String,
  /// The metric.
  name: MetricName,
  /// Which cards are compared.
  role: ScoreRole,
}

impl PairRoute {
  /// The route of the pair `request` names.
  ///
  /// # Errors
  ///
  /// [`ApiError::BadRequest`] for a missing run or label and a metric that is not one.
  pub(crate) fn new(request: &Request) -> Result<Self, DashError> {
    let (a, b, label) = (
      required(request, "a")?,
      required(request, "b")?,
      required(request, "label")?,
    );

    Ok(Self {
      sides: [a.to_owned(), b.to_owned()],
      label: label.to_owned(),
      name: metric_name(request.param("metric").unwrap_or("rank_percentile"))?,
      role: ScoreRole::of(request),
    })
  }
}

impl ViewRoute for PairRoute {
  type Picked = Scored;

  fn needs(&self) -> Needs {
    Needs::Lines
  }

  fn ids(&self) -> Vec<String> {
    match self.role {
      ScoreRole::HeldOut => Vec::new(),
      ScoreRole::Validation => self.sides.to_vec(),
    }
  }

  fn pick(&self, _: &Shared, run: &Key, view: &RunColumns) -> Result<Scored, DashError> {
    Ok(scored(run, view, &self.label))
  }

  fn answer(&self, shared: &Shared, picked: Vec<(Key, Scored)>) -> Result<Response, DashError> {
    let [a, b] = [self.sides[0].as_str(), self.sides[1].as_str()];
    let (label, name) = (self.label.as_str(), self.name);

    let (left, right) = if self.role == ScoreRole::HeldOut {
      (
        held_out_card(&shared.store, a, label)?,
        held_out_card(&shared.store, b, label)?,
      )
    } else {
      let mut picked = picked.into_iter();
      let mut next = || -> Result<Read, DashError> {
        let (run, scored) = picked
          .next()
          .ok_or_else(|| ApiError::NotFound("a pair names two runs".to_owned()))?;

        card_of(&run, label, scored)
      };

      (next()?, next()?)
    };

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
}

/// The per-query column of `name` on `card`.
fn column(card: &Scorecard, name: MetricName) -> Result<&[f64], DashError> {
  let per_query = &card.per_query;

  match name {
    MetricName::RankPercentile => Ok(&per_query.rank_percentile),
    MetricName::Mrr => Ok(&per_query.reciprocal),
    MetricName::BitsLowerBound => {
      Err(ApiError::NotFound("the bits lower bound is a bound over clusters, with no per-query column".into()).into())
    }
    MetricName::BalancedTop(k) => Err(
      ApiError::NotFound(format!(
        "balanced top-{k} weighs each word once, with no per-query column of equal weights"
      ))
      .into(),
    ),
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
pub(super) struct Named {
  /// The metric.
  pub(super) name: MetricName,
  /// Its basis, of which the gallery key is read.
  pub(super) basis: GalleryKey,
}

/// The gallery key of a basis.
#[derive(Deserialize)]
pub(super) struct GalleryKey {
  /// The key.
  pub(super) gallery_key: String,
}

/// The metrics of a card, each kept as bytes.
#[derive(Deserialize)]
struct Metrics {
  /// The metrics.
  #[serde(default)]
  metrics: Vec<Box<RawValue>>,
}

/// The metric `name` of a card, as bytes, with its gallery key.
pub(super) fn metric_in(card: &RawValue, name: MetricName) -> Option<(Box<RawValue>, String)> {
  let metrics: Metrics = serde_json::from_str(card.get()).ok()?;

  metrics.metrics.into_iter().find_map(|metric| {
    let named: Named = serde_json::from_str(metric.get()).ok()?;

    (named.name == name).then_some((metric, named.basis.gallery_key))
  })
}
