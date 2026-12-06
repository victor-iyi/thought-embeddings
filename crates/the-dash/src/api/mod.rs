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
//! GET /api/devices    /api/models    /api/library    /api/store?kind=&page=&size=    /api/artifacts/{key}
//! GET /api/artifacts/{key}/peek?path=
//! GET /api/data                         GET /api/data/{dataset}/{recording}
//! GET /api/data/{dataset}/{recording}/events?t0=&t1=
//! GET /api/data/{dataset}/{recording}/wave?stream=&t0=&t1=&ch=&px=              binary
//! GET /api/data/{dataset}/{recording}/spectrogram?stream=&ch=&t0=&t1=&px=&nfft=  binary
//! GET /api/data/{dataset}/{recording}/bands?stream=&t0=&t1=                      binary
//! GET /api/space/compare?a=&b=&role=    binary
//! GET /api/space/{run}?role=            GET /api/space/{run}/points?role=&method=   binary
//! GET /api/space/{run}/neighbours?row=&k=   GET /api/space/{run}/report?role=
//! GET /api/ops/options?parts=          GET /api/ops/command?action=
//! GET /api/jobs     /api/jobs/{id}      /api/jobs/{id}/log?from=
//! ```

mod columns;
mod compare;
#[cfg(test)]
pub(crate) mod counts;
mod data;
mod library;
mod lineage;
mod now;
mod peek;
mod report;
mod route;
mod runs;
mod series;
mod serve;
mod sourced;
mod space;
#[cfg(test)]
mod tests;
mod view;

pub use columns::{Axis, Point, reduce};
pub use now::free_bytes;

#[cfg(test)]
pub(crate) use columns::RunColumns;
pub(crate) use columns::{Columns, Tailed};
pub(crate) use compare::ScoreRole;
pub(crate) use library::registry;
pub(crate) use now::{JUST_FINISHED, Note, Now, Plans, StoreDisk, now_message};
pub(crate) use route::ApiRoute;
pub(crate) use runs::{encoded, now_unix_ms, settle};
pub(crate) use serve::get_async;
pub(crate) use sourced::{Row, Source};
pub(crate) use view::{Built, Sent, lines_after};

use std::num::NonZeroUsize;
use std::sync::Arc;

use the_runs::list::RunSummary;
use the_runs::plan::PlanFile;
use the_runs::{ReadOptions, RunReader, RunsError};
use the_store::{Key, Store};

use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// The errors of the `api` module.
///
/// # Examples
///
/// ```
/// use the_dash::api::ApiError;
///
/// let error = ApiError::BadRequest("the axis `pages` is not units, epochs or time".to_owned());
///
/// assert_eq!(error.to_string(), "the axis `pages` is not units, epochs or time");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ApiError {
  /// A parameter is missing or does not read.
  #[error("{0}")]
  BadRequest(String),
  /// What the request names does not exist.
  #[error("{0}")]
  NotFound(String),
  /// A read that several requests waited for failed: the one error each of them sees.
  #[error(transparent)]
  Shared(Arc<DashError>),
}

// One frees a request soon enough and keeps the global pool busy beside the other requests; more would only queue.
/// Reads in flight per request, and per scan: of the matrix's reports, the trails, the attention and the snapshot.
pub(crate) const FAN_OUT: NonZeroUsize = match NonZeroUsize::new(4) {
  Some(limit) => limit,
  None => NonZeroUsize::MIN,
};

/// The answer to `GET /api/...`, `path` without its leading `api`, read on this thread: views are built here rather
/// than awaited, for a caller that may not wait on the runtime. A server answers the routes that read views with
/// [`get_async`].
pub(crate) fn get(shared: &Shared, path: &[&str], request: &Request) -> Response {
  let Some(route) = ApiRoute::parse(path) else {
    return crate::http::not_found();
  };

  let answer = match route {
    ApiRoute::Meta => now::meta(shared),
    ApiRoute::Now => now::now(shared),
    ApiRoute::Runs => runs::list(shared, request),
    ApiRoute::Run(id) => serve::here(shared, Ok(runs::RunRoute::new(id))),
    ApiRoute::RunSeries(id) => serve::here(shared, series::SeriesRoute::new(shared, id, request)),
    ApiRoute::RunSystem(id) => series::system(shared, id, request),
    ApiRoute::RunCards(id) => serve::here(shared, Ok(runs::CardsRoute::new(id, request))),
    ApiRoute::RunReport(id) => report::report(shared, id),
    ApiRoute::RunEvents(id) => serve::here(shared, runs::EventsRoute::new(id, request)),
    ApiRoute::RunLineage(id) => serve::here(shared, Ok(lineage::LineageRoute::new(id))),
    ApiRoute::RunVerify(id) => lineage::verify(shared, id),
    ApiRoute::RunExport(id) => lineage::export(shared, id, request),
    ApiRoute::Diff => serve::here(shared, compare::DiffRoute::new(request)),
    ApiRoute::Pair => serve::here(shared, compare::PairRoute::new(request)),
    ApiRoute::Matrix => compare::matrix(shared, request),
    ApiRoute::Devices => library::devices(shared),
    ApiRoute::Models => library::models(shared),
    ApiRoute::Library => library::library(shared),
    ApiRoute::Store => library::store(shared, request),
    ApiRoute::Artifact(key) => library::artifact(shared, key),
    ApiRoute::ArtifactPeek(key) => peek::peek(shared, key, request),
    ApiRoute::Data => data::datasets(shared, request),
    ApiRoute::DataRecording(at) => data::recording(shared, at, request),
    ApiRoute::DataEvents(at) => data::events(shared, at, request),
    ApiRoute::DataWave(at) => data::wave(shared, at, request),
    ApiRoute::DataSpectrogram(at) => data::spectrogram(shared, at, request),
    ApiRoute::DataBands(at) => data::bands(shared, at, request),
    ApiRoute::SpaceIndex => space::index(shared),
    ApiRoute::SpaceCompare => space::compare(shared, request),
    ApiRoute::Space(run) => space::space(shared, run, request),
    ApiRoute::SpacePoints(run) => space::points(shared, run, request),
    ApiRoute::SpaceNeighbours(run) => space::neighbours(shared, run, request),
    ApiRoute::SpaceReport(run) => space::report(shared, run, request),
    ApiRoute::OpsOptions => Ok(crate::ops::options(shared, request)),
    ApiRoute::OpsCommand => Ok(crate::ops::command(shared, request)),
    ApiRoute::Jobs => Ok(crate::ops::list(shared)),
    ApiRoute::Job(id) => Ok(crate::ops::job(shared, id)),
    ApiRoute::JobLog(id) => Ok(crate::ops::log(shared, id, request)),
  };

  answer.unwrap_or_else(|error| refusal(&error))
}

/// The answer to a request that failed with `error`: 400 for a request that cannot be met, 404 for what does not
/// exist, 409 for an ambiguous name, 503 for a cancel, 500 for anything else.
pub(crate) fn refusal(error: &DashError) -> Response {
  let inner = innermost(error);

  if inner.is_cancelled() {
    return Response::error(503, "the server is stopping");
  }

  let status = status_of(inner);

  if status == 500 {
    tracing::warn!(%error, "a request failed");
  }

  Response::error(status, &the_store::WithCauses(error).to_string())
}

/// The HTTP status of a failed request's error.
fn status_of(error: &DashError) -> u16 {
  use the_lens::LensError;
  use the_view::ViewError;

  match error {
    DashError::Api(ApiError::BadRequest(_))
    | DashError::Lens(LensError::Unmatched(_))
    | DashError::View(ViewError::Request(_) | ViewError::Unmet { .. } | ViewError::NoStream { .. }) => 400,
    DashError::Api(ApiError::NotFound(_))
    | DashError::Runs(RunsError::UnknownRun { .. } | RunsError::Malformed { .. })
    | DashError::View(ViewError::NotBuilt(_))
    | DashError::Lens(LensError::NotApplicable(_) | LensError::Malformed { .. }) => 404,
    DashError::Runs(RunsError::AmbiguousRun { .. } | RunsError::NotLive { .. }) => 409,
    _ => 500,
  }
}

/// The error a shared failure carries, however deep.
fn innermost(error: &DashError) -> &DashError {
  match error {
    DashError::Api(ApiError::Shared(inner)) => innermost(inner),
    error => error,
  }
}

/// Opens the reader of run `id` with `options`: the one place the API opens a run, counted in tests.
///
/// # Errors
///
/// The errors of [`the_runs::open_with`].
pub(crate) fn open_run(store: &Store, id: &str, options: ReadOptions) -> Result<RunReader, DashError> {
  #[cfg(test)]
  counts::opened(store.root());

  Ok(the_runs::open_with(store, id, options)?)
}

/// Every run's summary, as [`the_runs::list()`] reads it: the one place the API lists runs, counted in tests.
///
/// # Errors
///
/// The errors of [`the_runs::list()`].
pub(crate) fn list_runs(store: &Store) -> Result<Vec<RunSummary>, DashError> {
  #[cfg(test)]
  counts::listed(store.root());

  Ok(the_runs::list(store)?)
}

/// The plan file `plan`: the one place the API reads one, counted in tests.
///
/// # Errors
///
/// The errors of [`the_runs::plan::read`].
pub(crate) fn read_plan(store: &Store, plan: &Key) -> Result<PlanFile, DashError> {
  #[cfg(test)]
  counts::plan_read(store.root());

  Ok(the_runs::plan::read(store, plan)?)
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
