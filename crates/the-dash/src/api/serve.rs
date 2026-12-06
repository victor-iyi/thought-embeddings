//! The routes that read a run's view, and the ones that wait on views, on the scan or on several reads at once, served
//! on the runtime: each resolves its runs on the call lane, awaits the views or the scan on the-io, and makes its
//! reply on the call lane.
//! The same routes answer through [`super::get`] too, for a caller that may not wait on the runtime.

use std::sync::{Arc, Mutex};

use the_io::IoError;
use the_store::io::Lane;
use the_store::{Cancel, Key};

use super::columns::RunColumns;
use super::view::{Needs, io_failure, view, view_here};
use super::{ApiRoute, FAN_OUT, compare, library, lineage, now, runs, series};
use crate::error::DashError;
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// A route that reads the views of the runs it names: what it takes of each under the column store's lock, then its
/// reply, made with the lock let go.
pub(crate) trait ViewRoute: Send + Sync + 'static {
  /// What it takes of one run's view.
  type Picked: Send + 'static;

  /// What it reads of a view.
  fn needs(&self) -> Needs;

  /// Whether its reply is computed from what it took and reads no file (a reduction), so it is made under a heavy
  /// permit on the global rayon pool rather than on the call lane.
  fn computes(&self) -> bool {
    false
  }

  /// The runs it reads, as the request names them.
  fn ids(&self) -> Vec<String>;

  /// What it takes of `run`'s view: only clones of what the reply needs.
  ///
  /// # Errors
  ///
  /// The route's refusal of what it found.
  fn pick(&self, shared: &Shared, run: &Key, view: &RunColumns) -> Result<Self::Picked, DashError>;

  /// The reply, from what it took of each run, in the order of [`ViewRoute::ids`].
  ///
  /// # Errors
  ///
  /// The route's refusal, and the errors of the files it reads beside the views.
  fn answer(&self, shared: &Shared, picked: Vec<(Key, Self::Picked)>) -> Result<Response, DashError>;
}

/// A failure of one of the reads a route runs at once.
enum Failed {
  /// The pool or the runtime gave up.
  Io(IoError),
  /// The read failed.
  Dash(Box<DashError>),
}

impl From<IoError> for Failed {
  fn from(error: IoError) -> Self {
    Self::Io(error)
  }
}

impl From<Failed> for DashError {
  fn from(failed: Failed) -> Self {
    match failed {
      Failed::Io(error) => io_failure(error),
      Failed::Dash(error) => *error,
    }
  }
}

/// The answer of `route` for a caller that may not wait on the runtime: each run resolved and its view read here.
///
/// # Errors
///
/// The route's refusal, and the errors of resolving, building and reading.
pub(super) fn here<R: ViewRoute>(shared: &Shared, route: Result<R, DashError>) -> Result<Response, DashError> {
  let route = route?;
  let mut picked = Vec::new();

  for id in route.ids() {
    let run = the_runs::list::resolve(&shared.store, &id)?;
    let taken = view_here(shared, run, route.needs(), |held| route.pick(shared, &run, held))??;
    picked.push((run, taken));
  }

  route.answer(shared, picked)
}

/// The answer of `route` on the runtime: its runs resolved on the call lane, at most [`FAN_OUT`] at once, each view
/// awaited, the reply made on the call lane.
///
/// # Errors
///
/// As [`here`], and [`DashError::Cancelled`] once the server stops.
pub(crate) async fn served<R: ViewRoute>(
  shared: &Arc<Shared>,
  route: Result<R, DashError>,
) -> Result<Response, DashError> {
  let route = Arc::new(route?);
  let ids = route.ids();
  let cancel = shared.cancel.clone();

  let picked = the_io::ordered(ids.len(), FAN_OUT, cancel.child(), |at, child| {
    let (shared, route) = (Arc::clone(shared), Arc::clone(&route));
    let id = ids.get(at).cloned().unwrap_or_default();

    async move {
      let run = resolve(&shared, id, &child).await?;
      let taken = view(&shared, run, route.needs(), &child, |held| {
        route.pick(&shared, &run, held)
      })
      .await
      .map_err(|error| Failed::Dash(Box::new(error)))?
      .map_err(|error| Failed::Dash(Box::new(error)))?;

      Ok::<_, Failed>((run, taken))
    }
  })
  .await?;

  if route.computes() {
    return computed(shared, route, picked, &cancel).await;
  }

  let shared = Arc::clone(shared);

  the_io::blocking(Lane::Call, &cancel, move |_| route.answer(&shared, picked))
    .await
    .map_err(io_failure)?
}

/// The reply of `route` from `picked`, made under one of the server's heavy permits on the global rayon pool, or in a
/// forked child, where that pool is refused, on the call lane.
///
/// # Errors
///
/// The route's refusal, and [`DashError::Cancelled`] once the server stops.
async fn computed<R: ViewRoute>(
  shared: &Arc<Shared>,
  route: Arc<R>,
  picked: Vec<(Key, R::Picked)>,
  cancel: &Cancel,
) -> Result<Response, DashError> {
  // The pool refuses before it starts a job, so exactly one of the two tries takes what was picked.
  let slot = Arc::new(Mutex::new(Some(picked)));
  let work = || {
    let (shared, route, slot) = (Arc::clone(shared), Arc::clone(&route), Arc::clone(&slot));

    move |_: &Cancel| {
      let picked = crate::locked(&slot).take().unwrap_or_default();

      route.answer(&shared, picked)
    }
  };

  crate::http::heavy_then(shared, cancel, work, |error| Err(io_failure(error))).await
}

/// The run `id` names, resolved on the call lane.
async fn resolve(shared: &Shared, id: String, cancel: &Cancel) -> Result<Key, Failed> {
  let store = shared.store.clone();
  let resolved = the_io::blocking(Lane::Call, cancel, move |_| the_runs::list::resolve(&store, &id)).await?;

  resolved.map_err(|error| Failed::Dash(Box::new(error.into())))
}

/// The answer to `GET /api/...` for a route that reads views or waits on several reads, `path` without its leading
/// `api`; any other route is answered by [`super::get`] on the call lane.
pub(crate) async fn get_async(shared: Arc<Shared>, path: Vec<String>, request: Request) -> Response {
  let parts = parts_of(&path);

  let answer = match ApiRoute::parse(&parts) {
    Some(ApiRoute::Run(id)) => served(&shared, Ok(runs::RunRoute::new(id))).await,
    Some(ApiRoute::RunEvents(id)) => served(&shared, runs::EventsRoute::new(id, &request)).await,
    Some(ApiRoute::RunCards(id)) => served(&shared, Ok(runs::CardsRoute::new(id, &request))).await,
    Some(ApiRoute::RunSeries(id)) => served(&shared, series::SeriesRoute::new(&shared, id, &request)).await,
    Some(ApiRoute::RunLineage(id)) => served(&shared, Ok(lineage::LineageRoute::new(id))).await,
    Some(ApiRoute::Diff) => served(&shared, compare::DiffRoute::new(&request)).await,
    Some(ApiRoute::Pair) => served(&shared, compare::PairRoute::new(&request)).await,
    Some(ApiRoute::Matrix) => compare::matrix_async(&shared, request).await,
    Some(ApiRoute::Now) => now::now_async(&shared).await,
    Some(ApiRoute::Runs) => runs::list_async(&shared, request).await,
    Some(ApiRoute::Devices) => library::devices_async(&shared).await,
    Some(ApiRoute::Library) => library::library_async(&shared).await,
    // The rest read no view: they are answered by `get` on the call lane, as a path the API does not serve is.
    Some(
      ApiRoute::Meta
      | ApiRoute::RunSystem(_)
      | ApiRoute::RunReport(_)
      | ApiRoute::RunVerify(_)
      | ApiRoute::RunExport(_)
      | ApiRoute::Models
      | ApiRoute::Store
      | ApiRoute::Artifact(_)
      | ApiRoute::ArtifactPeek(_)
      | ApiRoute::Data
      | ApiRoute::DataRecording(_)
      | ApiRoute::DataEvents(_)
      | ApiRoute::DataWave(_)
      | ApiRoute::DataSpectrogram(_)
      | ApiRoute::DataBands(_)
      | ApiRoute::SpaceIndex
      | ApiRoute::SpaceCompare
      | ApiRoute::Space(_)
      | ApiRoute::SpacePoints(_)
      | ApiRoute::SpaceNeighbours(_)
      | ApiRoute::SpaceReport(_)
      | ApiRoute::OpsOptions
      | ApiRoute::OpsCommand
      | ApiRoute::Jobs
      | ApiRoute::Job(_)
      | ApiRoute::JobLog(_),
    )
    | None => {
      let read = {
        let (shared, path) = (Arc::clone(&shared), path.clone());

        move |_: &Cancel| super::get(&shared, &parts_of(&path), &request)
      };

      return the_io::blocking(Lane::Call, &shared.cancel, read)
        .await
        .unwrap_or_else(|error| crate::http::failed(&error));
    }
  };

  answer.unwrap_or_else(|error| super::refusal(&error))
}

/// `path`'s segments as the dispatcher takes them.
fn parts_of(path: &[String]) -> Vec<&str> {
  path.iter().map(String::as_str).collect()
}
