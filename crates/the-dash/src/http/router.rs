//! The route table: which answer a request gets (the `POST`s: a run's control, a job submitted, a job controlled),
//! and how heavy each `GET /api/...` read is, which says where it runs.
//! The checks, the files and `/api/meta` are answered in memory on the runtime; a cheap read runs on the store's call
//! lane; a heavy one (a run reader, a chain walk, a verify, the store listing) on the global rayon pool under the
//! server's heavy-read permits.

use std::sync::Arc;

use super::Shared;
use super::handler::{self, Reply};
use super::request::{Method, Request};
use super::response::Response;
use crate::api::ApiRoute;

/// Where a `GET /api/...` read runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Weight {
  /// In memory, on the runtime.
  Inline,
  /// A few file or tier calls, on the store's call lane.
  Cheap,
  /// A run reader, a chain walk, a verify or the store listing: on the global rayon pool, under a heavy permit.
  Heavy,
  /// A read of runs' views, of the scan's list, or of several things at once: awaited on the runtime, its file calls
  /// on the call lane and its view builds as heavy reads.
  Views,
}

/// How heavy the read of `GET /api/{path}` is, `path` without its leading `api`; a path the API does not serve is
/// refused cheaply.
pub(super) fn weight(path: &[&str]) -> Weight {
  ApiRoute::parse(path).map_or(Weight::Cheap, weight_of)
}

/// How heavy `route`'s read is.
const fn weight_of(route: ApiRoute<'_>) -> Weight {
  match route {
    ApiRoute::Meta | ApiRoute::Jobs | ApiRoute::Job(_) | ApiRoute::JobLog(_) => Weight::Inline,
    ApiRoute::Now
    | ApiRoute::Runs
    | ApiRoute::Devices
    | ApiRoute::Library
    | ApiRoute::Diff
    | ApiRoute::Pair
    | ApiRoute::Matrix
    | ApiRoute::Run(_)
    | ApiRoute::RunEvents(_)
    | ApiRoute::RunCards(_)
    | ApiRoute::RunSeries(_)
    | ApiRoute::RunLineage(_) => Weight::Views,
    ApiRoute::Store
    | ApiRoute::RunSystem(_)
    | ApiRoute::RunVerify(_)
    | ApiRoute::RunExport(_)
    | ApiRoute::ArtifactPeek(_)
    | ApiRoute::DataSpectrogram(_)
    | ApiRoute::DataBands(_)
    | ApiRoute::DataWave(_)
    | ApiRoute::Space(_)
    | ApiRoute::SpaceCompare
    | ApiRoute::SpacePoints(_)
    | ApiRoute::SpaceNeighbours(_)
    | ApiRoute::SpaceReport(_) => Weight::Heavy,
    ApiRoute::RunReport(_)
    | ApiRoute::Models
    | ApiRoute::Artifact(_)
    | ApiRoute::OpsOptions
    | ApiRoute::OpsCommand
    | ApiRoute::Data
    | ApiRoute::DataRecording(_)
    | ApiRoute::DataEvents(_)
    | ApiRoute::SpaceIndex => Weight::Cheap,
  }
}

/// Where a request that passed [`super::checks::Guard::admit`] goes.
enum Route {
  /// An embedded file, by its path under `/assets/`.
  File(String),
  /// `GET /api/stream`: an event stream, its body streamed.
  Stream,
  /// `GET /api/...`, read at its weight.
  Api(Weight),
  /// `POST /api/runs/{id}/control`.
  Control(String),
  /// `POST /api/jobs`.
  Submit,
  /// `POST /api/jobs/{id}/{verb}`.
  JobControl(String, crate::ops::Verb),
  /// A refusal, already made.
  Refused(Response),
}

/// Where `request` goes.
fn route_of(shared: &Shared, request: &Request) -> Route {
  let path = request.path();

  match request.method {
    Method::Get | Method::Head => match path.as_slice() {
      [] => Route::File("index.html".to_owned()),
      ["assets", rest @ ..] => Route::File(rest.join("/")),
      ["api", "stream"] if request.method == Method::Get => Route::Stream,
      ["api", rest @ ..] => Route::Api(weight(rest)),
      _ => Route::Refused(not_found()),
    },
    Method::Post => {
      if let Err(refusal) = shared.guard.admit_post(request) {
        return Route::Refused(refusal);
      }

      match path.as_slice() {
        ["api", "runs", id, "control"] => Route::Control((*id).to_owned()),
        ["api", "jobs"] => Route::Submit,
        ["api", "jobs", id, verb] => match crate::ops::Verb::from_name(verb) {
          Some(verb) => Route::JobControl((*id).to_owned(), verb),
          None => Route::Refused(not_found()),
        },
        _ => Route::Refused(not_found()),
      }
    }
    Method::Options | Method::Other(_) => Route::Refused(
      Response::error(405, "only GET, HEAD and the control and job POSTs are served").with("Allow", "GET, HEAD, POST"),
    ),
  }
}

/// The answer to a request that passed [`super::checks::Guard::admit`].
pub(super) async fn route(shared: &Arc<Shared>, request: Request) -> Reply {
  match route_of(shared, &request) {
    Route::File(path) => match shared.files.answer(&path, &request) {
      Some((head, body)) => Reply::shared(head, body),
      None => Reply::from(not_found()),
    },
    Route::Stream => {
      let (head, body) = crate::stream::serve_stream(shared, request).await;

      Reply::streamed(head, body)
    }
    Route::Api(Weight::Inline) => {
      let path = request.path();

      Reply::from(crate::api::get(shared, &path[1..], &request))
    }
    Route::Api(Weight::Cheap) => Reply::from(handler::cheap(shared, request).await),
    Route::Api(Weight::Heavy) => Reply::from(handler::heavy(shared, request).await),
    Route::Api(Weight::Views) => {
      let path = request.path()[1..]
        .iter()
        .map(|segment| (*segment).to_owned())
        .collect();

      Reply::from(crate::api::get_async(Arc::clone(shared), path, request).await)
    }
    Route::Control(id) => Reply::from(crate::control::post(Arc::clone(shared), id, request.body).await),
    Route::Submit => Reply::from(crate::ops::submit(Arc::clone(shared), request.body).await),
    Route::JobControl(id, verb) => Reply::from(crate::ops::control(Arc::clone(shared), id, verb).await),
    Route::Refused(refusal) => Reply::from(refusal),
  }
}

/// The 404 answer.
pub(crate) fn not_found() -> Response {
  Response::error(404, "no such path")
}

#[cfg(test)]
mod tests {
  use super::{Weight, weight};

  #[test]
  fn reads_of_views_are_awaited_those_that_walk_a_run_the_store_or_a_signal_are_heavy_and_the_rest_cheap() {
    for views in [
      &["now"][..],
      &["runs"],
      &["devices"],
      &["library"],
      &["diff"],
      &["pair"],
      &["matrix"],
      &["runs", "a"],
      &["runs", "a", "series"],
      &["runs", "a", "events"],
      &["runs", "a", "cards"],
      &["runs", "a", "lineage"],
    ] {
      assert_eq!(weight(views), Weight::Views, "{views:?}");
    }

    for heavy in [
      &["store"][..],
      &["runs", "a", "verify"],
      &["runs", "a", "export"],
      &["runs", "a", "system"],
      &["artifacts", "k", "peek"],
      &["data", "ds", "rec", "spectrogram"],
      &["data", "ds", "rec", "bands"],
      &["data", "ds", "rec", "wave"],
      &["space", "r"],
      &["space", "compare"],
      &["space", "r", "points"],
      &["space", "r", "neighbours"],
      &["space", "r", "report"],
    ] {
      assert_eq!(weight(heavy), Weight::Heavy, "{heavy:?}");
    }

    for cheap in [
      &["runs", "a", "report"][..],
      &["models"],
      &["report"],
      &["artifacts", "k"],
      &["data"],
      &["data", "ds", "rec"],
      &["data", "ds", "rec", "events"],
      &["space"],
    ] {
      assert_eq!(weight(cheap), Weight::Cheap, "{cheap:?}");
    }

    for inline in [&["meta"][..], &["jobs"], &["jobs", "j1"], &["jobs", "j1", "log"]] {
      assert_eq!(weight(inline), Weight::Inline, "{inline:?}");
    }

    assert_eq!(weight(&["ops", "options"]), Weight::Cheap);
  }
}
