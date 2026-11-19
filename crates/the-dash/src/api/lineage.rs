//! A run's lineage, as `chain::read` finds it and as `the_runs::verify` checks it, and its exports. Neither moves an
//! artifact: no lock is taken, no losing copy is set aside.

use super::runs::{pins, segments};
use super::sourced::Source;
use super::{ApiError, ok, required};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// `GET /api/runs/{id}/lineage`: the chain as `chain::read` found it, its forks and losing local copies, and the
/// run's pins, for the lineage drawing.
pub(super) fn lineage(shared: &Shared, id: &str) -> Result<Response, DashError> {
  let store = &shared.store;
  let reader = the_runs::open(store, id)?;
  let run = *reader.run();
  let chain = reader.chain();

  let forks: Vec<serde_json::Value> = chain
    .forks
    .iter()
    .map(|fork| {
      serde_json::json!({ "ordinal": fork.ordinal, "key": fork.key, "named": fork.named, "held": fork.held,
        "source": Source::artifact(fork.key) })
    })
    .collect();
  let losers: Vec<serde_json::Value> = chain
    .losers
    .iter()
    .map(|loser| {
      serde_json::json!({ "ordinal": loser.ordinal, "key": loser.key, "output": loser.output,
        "source": Source::artifact(loser.key) })
    })
    .collect();

  ok(&serde_json::json!({
    "run": run,
    "record": reader.record(),
    "segments": segments(&reader),
    "forks": forks,
    "losers": losers,
    "unpushed": chain.unpushed,
    "pins": pins(store, &run)?,
  }))
}

/// `GET /api/runs/{id}/verify`: `the_runs::verify`, which walks the lineage with `chain::read` and moves nothing.
pub(super) fn verify(shared: &Shared, id: &str) -> Result<Response, DashError> {
  let report = the_runs::verify(&shared.store, id)?;

  let breaks: Vec<serde_json::Value> = report
    .breaks
    .iter()
    .map(|found| {
      serde_json::json!({ "ordinal": found.ordinal, "key": found.key, "text": found.to_string(),
        "source": Source::artifact(found.key) })
    })
    .collect();
  let losers: Vec<serde_json::Value> = report
    .losers
    .iter()
    .map(|loser| {
      serde_json::json!({ "ordinal": loser.ordinal, "key": loser.key, "output": loser.output,
        "text": format!("a local copy that lost at ordinal {}", loser.ordinal), "source": Source::artifact(loser.key) })
    })
    .collect();

  ok(&serde_json::json!({
    "run": report.run,
    "epoch": report.epoch,
    "clean": report.is_clean(),
    "links": report.links,
    "attempts": report.attempts,
    "scores": report.scores,
    "record": report.record,
    "breaks": breaks,
    "losers": losers,
  }))
}

/// `GET /api/runs/{id}/export?format=csv|tfevents|json`: the run in that format, as a file to save.
pub(super) fn export(shared: &Shared, id: &str, request: &Request) -> Result<Response, DashError> {
  let format: the_runs::export::Format = required(request, "format")?.parse().map_err(ApiError::BadRequest)?;
  let reader = the_runs::open(&shared.store, id)?;
  let mut bytes = Vec::new();

  the_runs::export::export(&shared.store, &reader, format, &mut bytes)?;

  let (content_type, extension) = match format {
    the_runs::export::Format::Csv => ("text/csv; charset=utf-8", "csv"),
    the_runs::export::Format::TfEvents => ("application/octet-stream", "tfevents"),
    the_runs::export::Format::Json => ("application/json", "json"),
  };
  let name = the_runs::pins::id(reader.run());

  Ok(Response::new(200, content_type, bytes).with(
    "Content-Disposition",
    format!("attachment; filename=\"{name}.{extension}\""),
  ))
}
