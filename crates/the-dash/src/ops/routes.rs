//! The jobs' routes: the command an action stands for, a job admitted from a `POST /api/jobs` body, the list, one job
//! and its log read from memory, and a job paused, resumed or cancelled. Every change is sent on the stream as a
//! `jobs` message, and new output is announced by its end offset in a `job-log` message.

use std::sync::Arc;
use std::time::Instant;

use the_runs::control::Request as RunRequest;
use the_store::io::Lane;
use the_store::{Closed, Key};

use super::action::{Action, Body, Context, Planned};
use super::child::{Signal, launch, signal};
use super::estimate::{Asked, Estimate, estimate};
use super::job::{JobState, JobView};
use super::jobs::{Handle, PausedBy, Refused};
use super::stop::kill;
use super::{Kind, LOG_READ, QUEUED};
use crate::http::Shared;
use crate::http::request::Request;
use crate::http::response::Response;

/// What a `POST /api/jobs/{id}/{verb}` asks of a job.
///
/// # Examples
///
/// ```
/// use the_dash::ops::Verb;
///
/// assert_eq!(Verb::from_name("pause"), Some(Verb::Pause));
/// assert_eq!(Verb::NAMES, ["cancel", "pause", "resume"]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(rename_all = "snake_case")]
pub enum Verb {
  /// End it: a queued job at once, a running one through its run's stop or SIGTERM, then SIGKILL.
  Cancel,
  /// Pause it: through its run's control, else SIGSTOP.
  Pause,
  /// Resume it the way it was paused.
  Resume,
}

/// Sends every job on the stream as a `jobs` message, and keeps it for streams that open later.
pub(crate) fn publish(shared: &Shared) {
  let jobs = serde_json::json!({ "jobs": shared.jobs.views() });

  shared.hub.send_jobs(Arc::from(jobs.to_string()));
}

/// Announces job `id`'s new output, by its end offset, as a `job-log` message: a page that shows the log reads what
/// it lacks from `/api/jobs/{id}/log`.
pub(crate) fn send_log(shared: &Shared, id: &str) {
  if let Some(to) = shared.jobs.unsent(id) {
    let message = serde_json::json!({ "id": id, "to": to });

    shared
      .hub
      .send_batch(None, &[crate::stream::Message::JobLog(Arc::from(message.to_string()))]);
  }
}

/// The command a job runs, as a person would type it: the binary, the dashboard's store, then the action's arguments.
fn argv(shared: &Shared, args: &[String]) -> Vec<String> {
  [
    "the".to_owned(),
    "--store".to_owned(),
    shared.store.root().display().to_string(),
  ]
  .into_iter()
  .chain(args.iter().cloned())
  .collect()
}

/// `action` read from JSON; the 400 that says what a body looks like when it does not read.
fn read_action(json: &[u8]) -> Result<Action, Response> {
  serde_json::from_slice::<Body>(json)
    .map(|body| body.action)
    .map_err(|error| {
      Response::error(
        400,
        &format!(
          r#"the body is {{"action": {{"kind": ..., ...}}}}, the kind one of {}: {error}"#,
          Kind::NAMES.join(", ")
        ),
      )
    })
}

/// `POST /api/jobs`: the action in `body` checked on the call lane, then admitted as a job, started at once when a
/// slot is free; 202 with the job, 400 for a bad action, 409 when [`QUEUED`] jobs wait already, 503 once the server
/// stops.
pub(crate) async fn submit(shared: Arc<Shared>, body: Vec<u8>) -> Response {
  let action = match read_action(&body) {
    Ok(action) => action,
    Err(refusal) => return refusal,
  };

  let planned = {
    let shared = Arc::clone(&shared);

    the_io::blocking(Lane::Call, &shared.cancel.clone(), move |_| plan(&shared, &action)).await
  };

  let planned = match planned {
    Ok(Ok(planned)) => planned,
    Ok(Err(refusal)) => return Response::error(400, &refusal),
    Err(error) => return crate::http::failed(&error),
  };

  match admit(&shared, planned) {
    Ok(view) => Response::json(202, &serde_json::json!({ "job": view })),
    Err(refusal) => refusal,
  }
}

/// `GET /api/ops/command?action=JSON[&free=true]`: what the job of `action` would run, checked as a `POST /api/jobs`
/// checks it: its label, its command and, for a push asked with `free=true`, the free bytes of the folder it writes to
/// (a read of a mount, so only the confirmation asks); 400 with the refusal. Served with control off too, so the page
/// can show the command to copy.
pub(crate) fn command(shared: &Shared, request: &Request) -> Response {
  let Some(json) = request.param("action") else {
    return Response::error(400, "the parameter `action` is required: an action, as JSON");
  };

  let action = match read_action(format!(r#"{{"action": {json}}}"#).as_bytes()) {
    Ok(action) => action,
    Err(refusal) => return refusal,
  };

  let free = request.param("free") == Some("true");

  match checked(shared, &action, |context| action.asked(context)) {
    Ok((planned, asked)) => Response::json(
      200,
      &serde_json::json!({
        "label": planned.label,
        "argv": argv(shared, &planned.args),
        "free_bytes": planned.target.as_deref().filter(|_| free).and_then(crate::api::free_bytes),
        "estimate": asked.and_then(|asked| estimated(shared, &asked)),
      }),
    ),
    Err(refusal) => Response::error(400, &refusal),
  }
}

/// The estimate of `asked` from the runs of the server's latest scan, else from a listing of the store; `None` when
/// neither reads.
fn estimated(shared: &Shared, asked: &Asked) -> Option<Estimate> {
  if let Some(scanned) = shared.hub.scanned() {
    return Some(estimate(asked, &scanned.summaries));
  }

  match the_runs::list::list(&shared.store) {
    Ok(runs) => Some(estimate(asked, &runs)),
    Err(error) => {
      tracing::debug!(%error, "the runs could not be listed for a training estimate");
      None
    }
  }
}

/// Admits `planned` as a job and starts it when a slot is free; the job as it stands.
///
/// # Errors
///
/// The 409 when [`QUEUED`] jobs wait already, the 503 once the server stops.
pub(crate) fn admit(shared: &Arc<Shared>, planned: Planned) -> Result<JobView, Response> {
  let argv = argv(shared, &planned.args);

  let admitted = shared.jobs.admit(planned, argv).map_err(|refused| match refused {
    Refused::Closed => Response::error(503, "the server is stopping; it starts no job"),
    Refused::Full => Response::error(
      409,
      &format!("{QUEUED} jobs wait already; cancel one or wait for a slot"),
    ),
  })?;

  tracing::info!(job = %admitted.view.id, kind = %admitted.view.kind, "a job was admitted");

  if admitted.start {
    launch(shared, &admitted.view.id);
  }

  publish(shared);

  Ok(admitted.view)
}

/// Admits a resume of the stopped `run` as a job, as the run's own page asks: the same job the Train tab starts, or,
/// for a run that failed before its first state, its `train run` started again.
///
/// # Errors
///
/// As [`admit`].
pub(crate) fn admit_resume(shared: &Arc<Shared>, run: Key) -> Result<JobView, Response> {
  admit(shared, super::action::resume_or_restart(&shared.store, run))
}

/// The action checked against the workspace: its catalogue as the host reads it, the registry, the compiled
/// backends and the configured tier, each read only for a kind that names what it holds. A catalogue the host cannot
/// read leaves the names to the command's own checks.
fn plan(shared: &Shared, action: &Action) -> Result<Planned, String> {
  checked(shared, action, |_| ()).map(|(planned, ())| planned)
}

/// [`plan`], and what `also` reads from the same context.
fn checked<T>(shared: &Shared, action: &Action, also: impl FnOnce(&Context<'_>) -> T) -> Result<(Planned, T), String> {
  let kind = action.kind();
  let catalogue = shared
    .workspace
    .as_ref()
    .filter(|_| kind.names_the_catalogue())
    .and_then(|workspace| match workspace.catalogue(&shared.store) {
      Ok(catalogue) => Some(catalogue),
      Err(error) => {
        tracing::warn!(%error, "the workspace's catalogue could not be read; a job's names are left to the command");
        None
      }
    });
  let registry = kind
    .names_a_model()
    .then(|| crate::api::registry(shared).ok())
    .flatten();
  let backends = backends(shared);

  let context = Context {
    store: &shared.store,
    catalogue: catalogue.as_ref(),
    registry: registry.as_ref(),
    backends: &backends,
    remote: shared.remote.as_deref(),
  };
  let planned = action.plan(&context)?;

  Ok((planned, also(&context)))
}

/// The backends the host says the binary was built with.
pub(crate) fn backends(shared: &Shared) -> Vec<String> {
  shared.host.built.as_array().map_or_else(Vec::new, |built| {
    built
      .iter()
      .filter_map(|backend| backend.as_str().map(str::to_owned))
      .collect()
  })
}

/// `GET /api/jobs`: every job, newest first, and the limit of jobs at once.
pub(crate) fn list(shared: &Shared) -> Response {
  Response::json(
    200,
    &serde_json::json!({ "jobs": shared.jobs.views(), "limit": shared.jobs.limit() }),
  )
}

/// `GET /api/jobs/{id}`.
pub(crate) fn job(shared: &Shared, id: &str) -> Response {
  match shared.jobs.view(id) {
    Some(view) => Response::json(200, &serde_json::json!({ "job": view })),
    None => unknown(id),
  }
}

/// `GET /api/jobs/{id}/log?from=N`: at most [`LOG_READ`] bytes of its output from offset `N` (0 by default).
pub(crate) fn log(shared: &Shared, id: &str, request: &Request) -> Response {
  let from = match request.param("from").map(str::parse::<u64>) {
    None => 0,
    Some(Ok(from)) => from,
    Some(Err(_)) => return Response::error(400, "the parameter `from` is not a number"),
  };

  match shared.jobs.log(id, from, LOG_READ) {
    Some(read) => Response::json(200, &read),
    None => unknown(id),
  }
}

/// The 404 of a job this server does not hold.
fn unknown(id: &str) -> Response {
  Response::error(
    404,
    &format!("no job `{id}` here; finished jobs are kept only for a while"),
  )
}

/// `POST /api/jobs/{id}/{verb}`: 200 with the job once done, 404 for no such job, 409 when its state does not allow
/// it.
pub(crate) async fn control(shared: Arc<Shared>, id: String, verb: Verb) -> Response {
  let Some(handle) = shared.jobs.handle(&id) else {
    return unknown(&id);
  };

  let done = match verb {
    Verb::Pause => pause(&shared, &handle).await,
    Verb::Resume => resume(&shared, &handle).await,
    Verb::Cancel => cancel(&shared, &handle).await,
  };

  if let Err(refusal) = done {
    return refusal;
  }

  tracing::info!(job = %id, %verb, "a job was controlled");
  publish(&shared);

  job(&shared, &id)
}

/// What a request to a job's run did.
pub(super) enum ByRun {
  /// The trainer acknowledged it.
  Done,
  /// The run is not live here: the job is controlled by signals instead.
  NotLive,
  /// It was refused or not answered in time.
  Refused(Response),
}

/// Sends `request` to the trainer of `run` through the run's own control, as the run's page does.
pub(super) async fn by_run(shared: &Arc<Shared>, run: Key, request: RunRequest) -> ByRun {
  let answer = crate::control::live(shared, run, request, Instant::now()).await;

  match answer.status {
    200 => ByRun::Done,
    404 | 409 => ByRun::NotLive,
    _ => ByRun::Refused(answer),
  }
}

/// The 409 of a job in `state`, which `verb` does not apply to.
fn not_now(handle: &Handle, verb: Verb) -> Response {
  Response::error(
    409,
    &format!("job {} is {}; it cannot {verb} now", handle.id, handle.state),
  )
}

/// Pauses a running job: through its run when it trains a known one, else with SIGSTOP to its process group. A pause
/// its run does not acknowledge in time leaves the job running until its run's state says it parked.
async fn pause(shared: &Arc<Shared>, handle: &Handle) -> Result<(), Response> {
  if handle.state != JobState::Running {
    return Err(not_now(handle, Verb::Pause));
  }

  if let Some(run) = handle.run {
    match by_run(shared, run, RunRequest::Pause).await {
      ByRun::Done => {
        shared.jobs.paused(&handle.id, Some(PausedBy::Run));
        return Ok(());
      }
      ByRun::NotLive => {}
      ByRun::Refused(refusal) => return Err(refusal),
    }
  }

  signal(handle.pid, Signal::Stop).map_err(|refusal| Response::error(409, &refusal))?;
  shared.jobs.paused(&handle.id, Some(PausedBy::Signal));

  Ok(())
}

/// Resumes a paused job the way it was paused.
async fn resume(shared: &Arc<Shared>, handle: &Handle) -> Result<(), Response> {
  if handle.state != JobState::Paused {
    return Err(not_now(handle, Verb::Resume));
  }

  if let (Some(PausedBy::Run), Some(run)) = (handle.paused_by, handle.run) {
    match by_run(shared, run, RunRequest::Resume).await {
      ByRun::Done | ByRun::NotLive => {
        shared.jobs.paused(&handle.id, None);
        return Ok(());
      }
      ByRun::Refused(refusal) => return Err(refusal),
    }
  }

  signal(handle.pid, Signal::Continue).map_err(|refusal| Response::error(409, &refusal))?;
  shared.jobs.paused(&handle.id, None);

  Ok(())
}

/// Cancels a job: a queued one at once; a running one through its run's stop when it trains a known run, else with
/// SIGTERM, then SIGKILL after the grace; a second cancel kills at once.
async fn cancel(shared: &Arc<Shared>, handle: &Handle) -> Result<(), Response> {
  if handle.state.finished() {
    return Err(not_now(handle, Verb::Cancel));
  }

  if shared.jobs.cancel_asked(&handle.id) {
    return Ok(());
  }

  if handle.cancel_asked {
    kill(handle);
    return Ok(());
  }

  super::stop::cancel(shared, handle).await;

  Ok(())
}
