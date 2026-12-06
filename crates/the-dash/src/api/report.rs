//! A run's held-out report, its cards sent byte for byte as the stored report holds them.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use serde_json::value::RawValue;
use the_runs::list::REPORT_JSON;
use the_runs::pins::Pin;
use the_store::{Key, Store};

use super::sourced::Source;
use super::{ApiError, ok};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::response::Response;

/// The reply of `GET /api/runs/{id}/report`.
#[derive(Debug, Serialize)]
struct ReportReply<'a> {
  /// The run.
  run: Key,
  /// The report's key.
  report: Key,
  /// Where it was read.
  source: Source,
  /// The record it scored.
  record: &'a RawValue,
  /// Each gallery's card.
  cards: BTreeMap<&'a str, SentCard<'a>>,
  /// The probes.
  probes: Option<&'a RawValue>,
  /// The model fit Verdict was told.
  model_fit: Option<&'a RawValue>,
  /// The notes.
  notes: Option<&'a RawValue>,
}

/// `report.json` with its cards kept as bytes.
#[derive(Debug, Deserialize)]
pub(super) struct ReportFile {
  /// The record it scored.
  record: Box<RawValue>,
  /// Each gallery's card.
  #[serde(default)]
  pub(super) cards: BTreeMap<String, ReportCard>,
  /// The probes.
  #[serde(default)]
  probes: Option<Box<RawValue>>,
  /// The model fit Verdict was told.
  #[serde(default)]
  model_fit: Option<Box<RawValue>>,
  /// The notes.
  #[serde(default)]
  notes: Option<Box<RawValue>>,
}

/// One gallery's card in a report.
#[derive(Debug, Deserialize)]
pub(super) struct ReportCard {
  /// The scorecard artifact's key.
  pub(super) key: Key,
  /// Verdict's JSON.
  pub(super) card: Box<RawValue>,
}

/// The report `report`, its cards kept as bytes; `None` when the store does not hold it.
///
/// # Errors
///
/// [`ApiError::NotFound`] when its `report.json` does not read or is not a report, and the store's errors.
pub(super) fn read_report(store: &Store, report: &Key) -> Result<Option<ReportFile>, DashError> {
  let Some((path, bytes)) = read_report_bytes(store, report)? else {
    return Ok(None);
  };

  serde_json::from_slice(&bytes)
    .map(Some)
    .map_err(|error| ApiError::NotFound(format!("{} is not a report: {error}", path.display())).into())
}

/// The bytes of the report `report`'s `report.json`, with its path; `None` when the store does not hold it.
///
/// # Errors
///
/// [`ApiError::NotFound`] when it does not read, and the store's errors.
pub(super) fn read_report_bytes(store: &Store, report: &Key) -> Result<Option<(PathBuf, Vec<u8>)>, DashError> {
  let Some(artifact) = store.get(report)? else {
    return Ok(None);
  };
  let path = artifact.path(REPORT_JSON)?;

  #[cfg(test)]
  super::counts::report_read(store.root());

  let bytes =
    std::fs::read(&path).map_err(|error| ApiError::NotFound(format!("{} does not read: {error}", path.display())))?;

  Ok(Some((path, bytes)))
}

/// One gallery's card as a reply sends it.
#[derive(Debug, Serialize)]
struct SentCard<'a> {
  /// The scorecard artifact's key.
  scorecard: Key,
  /// Where it was read: the report.
  source: Source,
  /// Verdict's JSON, byte for byte.
  card: &'a RawValue,
}

/// `GET /api/runs/{id}/report`: the held-out report, its cards byte for byte.
pub(super) fn report(shared: &Shared, id: &str) -> Result<Response, DashError> {
  let store = &shared.store;
  let run = the_runs::list::resolve(store, id)?;
  let report = store
    .without_tier()
    .pinned(&Pin::Report.name(&run))?
    .ok_or_else(|| ApiError::NotFound(format!("run {run} has no held-out report yet")))?;
  let file = read_report(store, &report)?
    .ok_or_else(|| ApiError::NotFound(format!("the report {report} is not in the store")))?;

  let source = Source::artifact(report);
  let cards: BTreeMap<&str, SentCard<'_>> = file
    .cards
    .iter()
    .map(|(label, card)| {
      (
        label.as_str(),
        SentCard {
          scorecard: card.key,
          source,
          card: &card.card,
        },
      )
    })
    .collect();

  ok(&ReportReply {
    run,
    report,
    source,
    record: &file.record,
    cards,
    probes: file.probes.as_deref(),
    model_fit: file.model_fit.as_deref(),
    notes: file.notes.as_deref(),
  })
}
