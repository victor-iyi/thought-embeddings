//! The JSON API: every `GET` endpoint over `the-runs` and the store. Every value of every reply comes with its source,
//! scorecards are sent byte for byte as Verdict wrote them, and nothing here moves an artifact: the store is only
//! read, a run's chain is read with `chain::read` when its page asks for it, and no run's lock is ever taken.
//!
//! ```text
//! GET /api/meta                         store root, host, version, built backends, control on or off
//! GET /api/now                          the live strip, matrices in motion, attention, just finished
//! GET /api/runs?state=&q=&plan=         run summaries
//! GET /api/runs/{id}                    the card or open.json, status, states, segments, pins
//! GET /api/runs/{id}/series?names=&x=&px=
//! GET /api/runs/{id}/cards?purpose=&label=
//! GET /api/runs/{id}/report
//! GET /api/runs/{id}/system?px=
//! GET /api/runs/{id}/events?after=&kinds=
//! GET /api/runs/{id}/lineage            GET /api/runs/{id}/verify
//! GET /api/runs/{id}/export?format=csv|tfevents|json
//! GET /api/diff?runs=a,b,c              GET /api/pair?a=&b=&label=&metric=&role=
//! GET /api/matrix?plan=&label=&metric=&role=
//! GET /api/devices    /api/models    /api/library    /api/store    /api/artifacts/{key}
//! ```

mod columns;
mod compare;
mod library;
mod lineage;
mod now;
mod report;
mod runs;
mod series;
mod sourced;

pub use columns::{Axis, Point, reduce};
pub use now::free_bytes;

#[cfg(test)]
pub(crate) use columns::RunColumns;
pub(crate) use columns::{Columns, Growing};
pub(crate) use now::{JUST_FINISHED, Plans, StoreDisk, now_message};
pub(crate) use runs::{encoded, now_unix_ms, settle};
pub(crate) use sourced::{Row, Source};

use the_runs::RunsError;

use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// The errors of the `api` module.
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
  /// A parameter is missing or does not read.
  #[error("{0}")]
  BadRequest(String),
  /// What the request names does not exist.
  #[error("{0}")]
  NotFound(String),
}

/// The answer to `GET /api/...`, `path` without its leading `api`.
pub(crate) fn get(shared: &Shared, path: &[&str], request: &Request) -> Response {
  let answer = match path {
    ["meta"] => now::meta(shared),
    ["now"] => now::now(shared),
    ["runs"] => runs::list(shared, request),
    ["runs", id] => runs::run(shared, id),
    ["runs", id, "series"] => series::series(shared, id, request),
    ["runs", id, "system"] => series::system(shared, id, request),
    ["runs", id, "cards"] => runs::cards(shared, id, request),
    ["runs", id, "report"] => report::report(shared, id),
    ["runs", id, "events"] => runs::events(shared, id, request),
    ["runs", id, "lineage"] => lineage::lineage(shared, id),
    ["runs", id, "verify"] => lineage::verify(shared, id),
    ["runs", id, "export"] => lineage::export(shared, id, request),
    ["diff"] => compare::diff(shared, request),
    ["pair"] => compare::pair(shared, request),
    ["matrix"] => compare::matrix(shared, request),
    ["devices"] => library::devices(shared),
    ["models"] => library::models(shared),
    ["library"] => library::library(shared),
    ["store"] => library::store(shared),
    ["artifacts", key] => library::artifact(shared, key),
    _ => return crate::http::not_found(),
  };

  answer.unwrap_or_else(|error| refusal(&error))
}

/// The answer to a request that failed with `error`: 400 for a bad parameter, 404 for what does not exist, 409 for
/// an ambiguous name, 500 for anything else.
pub(crate) fn refusal(error: &DashError) -> Response {
  let status = match error {
    DashError::Api(ApiError::BadRequest(_)) => 400,
    DashError::Api(ApiError::NotFound(_)) | DashError::Runs(RunsError::UnknownRun { .. }) => 404,
    DashError::Runs(RunsError::AmbiguousRun { .. } | RunsError::NotLive { .. }) => 409,
    _ => 500,
  };

  if status == 500 {
    tracing::warn!(%error, "a request failed");
  }

  Response::error(status, &error.to_string())
}

/// A required query parameter.
///
/// # Errors
///
/// [`ApiError::BadRequest`] naming it when it is missing or empty.
fn required<'a>(request: &'a Request, name: &str) -> Result<&'a str, DashError> {
  request
    .param(name)
    .filter(|value| !value.is_empty())
    .ok_or_else(|| ApiError::BadRequest(format!("the parameter `{name}` is required")).into())
}

/// A comma-separated query parameter as its non-empty items.
fn list_param<'a>(request: &'a Request, name: &str) -> Vec<&'a str> {
  request
    .param(name)
    .map_or_default(|value| value.split(',').filter(|item| !item.is_empty()).collect())
}

/// The runs a stream or a comparison names: the `runs` parameter's items.
pub(crate) fn list_runs_param(request: &Request) -> Vec<&str> {
  list_param(request, "runs")
}

/// A numeric query parameter, `default` when absent.
///
/// # Errors
///
/// [`ApiError::BadRequest`] when it is not a number.
fn number_param(request: &Request, name: &str, default: u64) -> Result<u64, DashError> {
  request.param(name).map_or(Ok(default), |value| {
    value
      .parse()
      .map_err(|_| ApiError::BadRequest(format!("the parameter `{name}` is not a number")).into())
  })
}

/// A JSON reply of 200.
#[expect(
  clippy::unnecessary_wraps,
  reason = "every endpoint returns a Result; this is their last step"
)]
fn ok(value: &impl serde::Serialize) -> Result<Response, DashError> {
  Ok(Response::json(200, value))
}
