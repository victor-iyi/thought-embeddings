//! `/api/matrix`: a plan's cells with their runs' states and the chosen metric, and Verdict's summary row, each cell's
//! report read once for both.

use std::collections::BTreeSet;
use std::sync::Arc;

use serde::Serialize;
use serde_json::value::RawValue;
use the_io::IoError;
use the_runs::plan::PlanFile;
use the_store::io::Lane;
use the_store::{Key, Store};
use the_verdict::artifacts::report::Report as VerdictReport;
use the_verdict::{MetricName, PlanCell};

use super::super::FAN_OUT;
use super::super::report::{ReportFile, read_report_bytes};
use super::super::runs::plan_key;
use super::super::sourced::Source;
use super::super::view::io_failure;
use super::super::{ApiError, ok, required};
use super::{Named, metric_in, metric_name};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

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

/// What a matrix reads before its reports: the plan, its cells, their runs' summaries, and the metric and role asked
/// for.
pub(in crate::api) struct MatrixHead {
  /// The plan.
  plan: Key,
  /// Its file.
  file: PlanFile,
  /// Its cells, in plan order.
  cells: Vec<the_runs::plan::Cell>,
  /// Each cell's run's summary.
  summaries: Vec<the_runs::list::RunSummary>,
  /// The metric asked for.
  name: MetricName,
  /// Whether the held-out role was asked for.
  held_out: bool,
  /// The label asked for.
  label: Option<String>,
}

/// One cell's report, read once: the dash's form, its cards kept as bytes, and Verdict's, or why Verdict's does not
/// read.
pub(in crate::api) type CellReport = Option<(ReportFile, Result<VerdictReport, the_verdict::VerdictError>)>;

/// What `GET /api/matrix` reads before the reports.
///
/// # Errors
///
/// [`ApiError::BadRequest`] for a missing plan or a metric that is not one, [`ApiError::NotFound`] for a plan nobody
/// knows, and the store's errors.
fn matrix_head(shared: &Shared, request: &Request) -> Result<MatrixHead, DashError> {
  let store = &shared.store;
  let plan = plan_key(store, required(request, "plan")?)?;
  let file = super::super::read_plan(store, &plan)?;
  let cells = the_runs::plan::cells(store, &plan)?;
  let mut summaries = the_runs::list::plan(store, &file.runs)?;
  super::super::runs::foreign(shared, &mut summaries);

  Ok(MatrixHead {
    plan,
    file,
    cells,
    summaries,
    name: metric_name(request.param("metric").unwrap_or("rank_percentile"))?,
    held_out: request.param("role") == Some("held_out"),
    label: request.param("label").map(str::to_owned),
  })
}

/// The report `report`, read once and parsed as the dash's form and as Verdict's; `None` when the store lacks it.
///
/// # Errors
///
/// As [`read_report_bytes`].
fn cell_report(store: &Store, report: Option<Key>) -> Result<CellReport, DashError> {
  let Some(report) = report else {
    return Ok(None);
  };
  let Some((path, bytes)) = read_report_bytes(store, &report)? else {
    return Ok(None);
  };

  let file: ReportFile = serde_json::from_slice(&bytes)
    .map_err(|error| ApiError::NotFound(format!("{} is not a report: {error}", path.display())))?;
  let verdict = serde_json::from_slice(&bytes).map_err(|source| the_verdict::VerdictError::Json { path, source });

  Ok(Some((file, verdict)))
}

/// `GET /api/matrix?plan=&label=&metric=&role=`: a plan's cells with their runs' states and the chosen metric, and
/// Verdict's summary row.
pub(in crate::api) fn matrix(shared: &Shared, request: &Request) -> Result<Response, DashError> {
  let head = matrix_head(shared, request)?;
  let reports = head
    .cells
    .iter()
    .map(|cell| cell_report(&shared.store, cell.report))
    .collect::<Result<Vec<_>, _>>()?;

  matrix_reply(head, reports)
}

/// [`matrix`] on the runtime: the head on the call lane, then every cell's report read once, at most [`FAN_OUT`] at
/// once, each on the call lane.
///
/// # Errors
///
/// As [`matrix`], and [`DashError::Cancelled`] once the server stops.
pub(in crate::api) async fn matrix_async(shared: &Arc<Shared>, request: Request) -> Result<Response, DashError> {
  let cancel = shared.cancel.clone();
  let head = {
    let shared = Arc::clone(shared);

    the_io::blocking(Lane::Call, &cancel, move |_| matrix_head(&shared, &request))
      .await
      .map_err(io_failure)??
  };
  let reports: Vec<Option<Key>> = head.cells.iter().map(|cell| cell.report).collect();

  let read = the_io::ordered(reports.len(), FAN_OUT, cancel.child(), |at, child| {
    let (store, report) = (shared.store.clone(), reports.get(at).copied().flatten());

    async move {
      let read = the_io::blocking(Lane::Call, &child, move |_| cell_report(&store, report)).await;

      read.map_err(Reading::Io)?.map_err(Reading::Dash)
    }
  })
  .await;
  let reports = read.map_err(|reading| match reading {
    Reading::Io(error) => io_failure(error),
    Reading::Dash(error) => error,
  })?;

  the_io::compute(None, &cancel, move |_| matrix_reply(head, reports))
    .await
    .map_err(io_failure)?
}

/// A failure of one of a matrix's report reads.
enum Reading {
  /// The pool gave up.
  Io(IoError),
  /// The read failed.
  Dash(DashError),
}

impl From<IoError> for Reading {
  fn from(error: IoError) -> Self {
    Self::Io(error)
  }
}

/// The reply of a matrix from its head and each cell's report.
fn matrix_reply(head: MatrixHead, reports: Vec<CellReport>) -> Result<Response, DashError> {
  let MatrixHead {
    plan,
    file,
    cells,
    summaries,
    name,
    held_out,
    label,
  } = head;

  // Every report's labels are known before a cell picks one, so every cell and the summary row show the same gallery.
  let labels: BTreeSet<String> = reports
    .iter()
    .flatten()
    .flat_map(|(report, _)| report.cards.keys().cloned())
    .collect();
  let label = label.or_else(|| labels.first().cloned());
  let mut rows = Vec::with_capacity(cells.len());
  let mut verdicts = Vec::with_capacity(cells.len());

  for ((cell, summary), report) in cells.iter().zip(&summaries).zip(reports) {
    let (report, verdict) = match report {
      Some((report, verdict)) => (Some(report), Some(verdict)),
      None => (None, None),
    };
    verdicts.push(verdict);

    let (metric, source) = if held_out {
      let found = report
        .and_then(|mut report| label.as_ref().and_then(|label| report.cards.remove(label)))
        .and_then(|card| metric_in(&card.card, name));

      (found, cell.report.map(Source::artifact))
    } else {
      // A validation cell shows its run's selection: of its report only the labels are needed.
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
      let cards = plan_cells
        .iter()
        .zip(verdicts)
        .map(|(cell, verdict)| Ok(the_verdict::plan_card(cell, verdict.transpose()?, label)))
        .collect::<Result<Vec<_>, the_verdict::VerdictError>>()?;

      Some(the_verdict::plan_summary_from_cards(&plan_cells, cards, label)?)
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
