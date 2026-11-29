//! Run control behind the request checks: a pause, resume, stop or seal written for a live run's trainer, a resume of a
//! stopped run started as a child (at most a few at once), and a request left on the tier for a run another machine
//! holds. A request to a live trainer keeps the trainer's turn until it is answered, and requests from this server
//! queue for it in arrival order. Also the start-up tokens, made from the system's random source.

mod turns;

use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use the_runs::RunsError;
use the_runs::control::Request;
use the_runs::event::Origin;
use the_runs::list::State;
use the_store::Key;
use the_store::io::Lane;

use self::turns::Kept;
pub(crate) use self::turns::Turns;
use crate::http::Shared;
use crate::http::response::Response;

/// The errors of the `control` module.
///
/// # Examples
///
/// ```
/// use the_dash::control::ControlError;
///
/// let error = ControlError::Random(std::io::Error::other("no entropy"));
///
/// assert_eq!(error.to_string(), "cannot read the system's random source");
/// assert_eq!(the_store::WithCauses(&error).to_string(), "cannot read the system's random source: no entropy");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum ControlError {
  /// The system's random source could not be read.
  #[error("cannot read the system's random source")]
  Random(#[source] std::io::Error),
}

// The same pause as the trainer's own clients take between reads of its status.
/// How long a control request waits between two reads of the trainer's status.
pub(crate) const ACK_PAUSE: Duration = Duration::from_millis(20);

/// The bytes of a token: 128 bits.
const TOKEN_BYTES: usize = 16;

/// A token of 128 bits from the system's random source, as hex.
///
/// # Errors
///
/// [`ControlError::Random`] when the source cannot be read.
pub fn token() -> Result<String, ControlError> {
  use std::fmt::Write;

  let bytes = random()?;

  Ok(
    bytes
      .iter()
      .fold(String::with_capacity(2 * TOKEN_BYTES), |mut hex, byte| {
        let _ = write!(hex, "{byte:02x}");
        hex
      }),
  )
}

/// 128 bits from `/dev/urandom`.
///
/// # Errors
///
/// [`ControlError::Random`] when it cannot be read.
#[cfg(unix)]
fn random() -> Result<[u8; TOKEN_BYTES], ControlError> {
  use std::io::Read;

  let mut bytes = [0_u8; TOKEN_BYTES];
  std::fs::File::open("/dev/urandom")
    .and_then(|mut source| source.read_exact(&mut bytes))
    .map_err(ControlError::Random)?;

  Ok(bytes)
}

// Without a stable random API in `std`, the hasher keys the standard library draws from the system's source at start
// are the one random source left; two independent hashers give 128 bits.
/// 128 bits from the system's source, through the standard library's randomly keyed hashers.
///
/// # Errors
///
/// Never; the signature matches the Unix one.
#[cfg(not(unix))]
fn random() -> Result<[u8; TOKEN_BYTES], ControlError> {
  use std::hash::{BuildHasher, RandomState};

  let mut bytes = [0_u8; TOKEN_BYTES];
  let (low, high) = bytes.split_at_mut(TOKEN_BYTES / 2);
  low.copy_from_slice(&RandomState::new().hash_one(std::process::id()).to_le_bytes());
  high.copy_from_slice(&RandomState::new().hash_one(std::time::SystemTime::now()).to_le_bytes());

  Ok(bytes)
}

/// The body of a control request.
#[derive(Debug, Deserialize)]
struct Body {
  /// What is asked.
  request: Request,
}

/// What a control request did.
#[derive(Debug, Serialize)]
#[serde(tag = "did", rename_all = "snake_case")]
enum Did {
  /// The trainer acknowledged the request.
  Acknowledged {
    /// The request's id.
    id: u64,
    /// The state the trainer wrote with its answer.
    state: State,
  },
  /// A child was started to resume the run.
  Started {
    /// The child's process id.
    pid: u32,
    /// The command it runs.
    command: String,
  },
  /// The request was left on the tier for the machine that holds the run.
  Tier {
    /// What the page tells the person.
    note: &'static str,
  },
}

/// Children started to resume runs, at most a fixed number alive at once.
#[derive(Debug)]
pub(crate) struct Children {
  /// The children not yet seen to exit.
  alive: Mutex<Vec<Child>>,
  /// The most alive at once.
  limit: usize,
}

impl Children {
  /// No child yet; at most `limit` at once.
  pub(crate) fn new(limit: usize) -> Self {
    Self {
      alive: Mutex::new(Vec::new()),
      limit,
    }
  }

  /// Starts `exe train resume RUN --detach` on the store at `root`, unless `limit` children are alive.
  ///
  /// No evaluation flag is passed: the resumed run evaluates on its held-out subject as its start chose, which its
  /// newest state records.
  ///
  /// # Examples
  ///
  /// [`post`] runs it for a `{"request": "resume"}` on a stopped run; the child it starts runs
  ///
  /// ```text
  /// THE_STORE=<root> the train resume <RUN> --detach
  /// ```
  fn start(&self, exe: &Path, run: &Key, root: &Path) -> Result<(u32, String), Response> {
    let mut alive = self
      .alive
      .lock()
      .map_err(|_| Response::error(500, "the children's list is poisoned"))?;
    alive.retain_mut(|child| matches!(child.try_wait(), Ok(None)));

    if alive.len() >= self.limit {
      return Err(Response::error(
        429,
        "as many runs are being resumed as the dashboard starts at once",
      ));
    }

    let command = format!("{} train resume {run} --detach", exe.display());
    let child = Command::new(exe)
      .args(["train", "resume", &run.to_hex(), "--detach"])
      .env(the_store::STORE_ENV, root)
      .stdin(Stdio::null())
      .stdout(Stdio::null())
      .stderr(Stdio::null())
      .spawn()
      .map_err(|error| Response::error(500, &format!("`{command}` did not start: {error}")))?;
    let pid = child.id();

    tracing::info!(%run, pid, "resuming a run as a child of the dashboard");
    alive.push(child);

    Ok((pid, command))
  }
}

/// What a resume of `state` does: ask a live trainer, start a child, or ask the tier; `None` for nothing.
#[must_use]
pub(crate) fn resume_by(state: State, claimed_elsewhere: bool) -> Option<&'static str> {
  match state {
    State::Running | State::Paused | State::Preparing | State::Finishing => Some("request"),
    State::Stopped | State::Stale | State::Failed => Some("start"),
    State::Claimed => Some("tier"),
    State::Pending if claimed_elsewhere => Some("tier"),
    _ => None,
  }
}

/// What the first, blocking part of a control request found.
#[derive(Debug)]
enum Found {
  /// It is answered.
  Answered(Response),
  /// The run is live here: `request` goes to its trainer.
  Live {
    /// The run.
    run: Key,
    /// What is asked.
    request: Request,
  },
}

/// What one try to send a request to a live trainer did.
#[derive(Debug)]
enum Posted {
  /// It is answered.
  Answered(Response),
  /// The request went to the live trainer, whose turn is still held; its acknowledgement is awaited.
  Sent {
    /// The request's id, and the trainer's turn until it is given up.
    kept: Kept,
  },
  /// A client in another process holds the trainer's turn now: nothing was sent, and the send is tried again.
  Queued,
}

/// `POST /api/runs/{id}/control`: the request in `body` for run `id`.
///
/// The file and tier work runs on the store's call lane; no wait holds a thread. A request to a live trainer holds
/// the trainer's turn from its send until its acknowledgement (200), the server's control wait (504), or the server's
/// stop (503), so no client, of this server or of another process, replaces it before it is answered. This server's
/// requests to one trainer queue first come, first served. The wait reads the trainer's status on the lane every
/// [`ACK_PAUSE`].
pub(crate) async fn post(shared: Arc<Shared>, id: String, body: Vec<u8>) -> Response {
  let started = Instant::now();
  let cancel = shared.cancel.clone();

  let found = {
    let (shared, id) = (Arc::clone(&shared), id.clone());

    the_io::blocking(Lane::Call, &cancel, move |_| post_now(&shared, &id, &body)).await
  };

  let (run, request) = match found {
    Ok(Found::Answered(response)) => return response,
    Ok(Found::Live { run, request }) => (run, request),
    Err(error) => return crate::http::failed(&error),
  };

  // This server's place in the run's queue, held to the end of this request.
  let mut turn = shared.turns.enter(run);

  if let Err(refusal) = turn.take(&shared, request, started).await {
    return refusal;
  }

  loop {
    // The run is resolved and observed once; a retry only tries the send again.
    let posted = {
      let shared = Arc::clone(&shared);

      the_io::blocking(Lane::Call, &cancel, move |_| send_now(&shared, run, request)).await
    };

    match posted {
      Ok(Posted::Answered(response)) => return response,
      Ok(Posted::Sent { kept }) => {
        let response = acknowledged(&shared, run, request, kept.id(), started).await;
        kept.release().await;

        return response;
      }
      Ok(Posted::Queued) => {
        if started.elapsed() >= shared.limits.control_wait {
          // Never sent: its turn did not come in time, which `control::send` reports as request 0.
          return Response::error(504, &not_acknowledged(run, request, 0, started).to_string());
        }

        if let Some(stopping) = pause(&shared, started).await {
          return stopping;
        }
      }
      Err(error) => return crate::http::failed(&error),
    }
  }
}

/// Waits for the trainer of `run` to acknowledge request `id`: the trainer's status read on the call lane, a pause
/// between reads raced with the server's cancel.
async fn acknowledged(shared: &Arc<Shared>, run: Key, request: Request, id: u64, started: Instant) -> Response {
  loop {
    let read = {
      let store = shared.store.clone();

      the_io::blocking(Lane::Call, &shared.cancel, move |_| {
        the_runs::live::read_status(&the_runs::live::folder(&store, &run)?)
      })
      .await
    };

    match read {
      Ok(Ok(Some(status))) if status.control_ack >= id => {
        return Response::json(
          200,
          &Did::Acknowledged {
            id,
            state: status.state,
          },
        );
      }
      Ok(Ok(_)) => {}
      Ok(Err(error)) => return crate::api::refusal(&error.into()),
      Err(error) => return crate::http::failed(&error),
    }

    if started.elapsed() >= shared.limits.control_wait {
      return Response::error(504, &not_acknowledged(run, request, id, started).to_string());
    }

    if let Some(stopping) = pause(shared, started).await {
      return stopping;
    }
  }
}

/// Waits [`ACK_PAUSE`], or less when the control wait ends sooner; the 503 when the server stops first.
async fn pause(shared: &Shared, started: Instant) -> Option<Response> {
  let left = shared.limits.control_wait.saturating_sub(started.elapsed());

  tokio::select! {
    biased;
    () = shared.cancel.cancelled() => Some(Response::error(503, "the server is stopping")),
    () = tokio::time::sleep(ACK_PAUSE.min(left)) => None,
  }
}

/// The error a request not acknowledged in time reads as, with the time really waited.
fn not_acknowledged(run: Key, request: Request, id: u64, started: Instant) -> RunsError {
  RunsError::NotAcknowledged {
    run,
    request,
    id,
    waited_ms: started.elapsed().as_millis(),
  }
}

/// The first blocking part of a control request: the body read, the run resolved and observed, then a live run
/// handed back for its send, a child started, or the request left on the tier.
fn post_now(shared: &Shared, id: &str, body: &[u8]) -> Found {
  let Ok(Body { request }) = serde_json::from_slice::<Body>(body) else {
    return Found::Answered(Response::error(
      400,
      r#"the body is {"request": "pause" | "resume" | "stop" | "seal"}"#,
    ));
  };

  let run = match the_runs::list::resolve(&shared.store, id) {
    Ok(run) => run,
    Err(error) => return Found::Answered(crate::api::refusal(&error.into())),
  };

  let observed = match the_runs::live::observe(&shared.store, &run) {
    Ok(observed) => observed,
    Err(error) => return Found::Answered(crate::api::refusal(&error.into())),
  };

  if observed.as_ref().is_some_and(|observed| observed.live) {
    return Found::Live { run, request };
  }

  if shared.claims.holds(&run) {
    return Found::Answered(remote(shared, &run, request));
  }

  let stopped = observed
    .as_ref()
    .is_some_and(|observed| matches!(observed.state, State::Stopped | State::Stale | State::Failed));

  if request == Request::Resume && stopped {
    let exe = match &shared.exe {
      Some(exe) => exe.clone(),
      None => match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => {
          return Found::Answered(Response::error(500, &format!("this binary's path is unknown: {error}")));
        }
      },
    };

    return Found::Answered(match shared.children.start(&exe, &run, shared.store.root()) {
      Ok((pid, command)) => Response::json(202, &Did::Started { pid, command }),
      Err(refusal) => refusal,
    });
  }

  Found::Answered(Response::error(
    409,
    &format!("run {run} is not live here; only a stopped run is resumed"),
  ))
}

/// Writes `request` for the live trainer of `run` without waiting: sent with the trainer's turn kept, its
/// acknowledgement awaited; not sent while a client in another process holds that turn; or refused.
fn send_now(shared: &Shared, run: Key, request: Request) -> Posted {
  match the_runs::control::send_held(&shared.store, &run, request, Origin::Dashboard) {
    Ok(held) => Posted::Sent { kept: Kept::new(held) },
    Err(RunsError::NotAcknowledged { id: 0, .. }) => Posted::Queued,
    Err(error) => Posted::Answered(crate::api::refusal(&error.into())),
  }
}

/// Leaves `request` on the tier for the machine whose claim holds `run`.
fn remote(shared: &Shared, run: &Key, request: Request) -> Response {
  let Some(tier) = &shared.tier else {
    return Response::error(409, "no tier is attached");
  };

  match the_runs::claims::request(tier.as_ref(), run, request, Origin::Dashboard) {
    Ok(true) => Response::json(
      202,
      &Did::Tier {
        note: "takes effect within 30 s",
      },
    ),
    Ok(false) => Response::error(409, "no machine holds this run's claim now"),
    Err(error) => crate::api::refusal(&error.into()),
  }
}
