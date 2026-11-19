//! Run control behind the request checks: a pause, resume, stop or seal written for a live run's trainer, a resume of a
//! stopped run started as a child (at most a few at once), and a request left on the tier for a run another machine
//! holds. Also the start-up tokens, made from the system's random source.

use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use the_runs::RunsError;
use the_runs::control::Request;
use the_runs::event::Origin;
use the_runs::list::State;
use the_store::Key;

use crate::http::Shared;
use crate::http::response::Response;

/// The errors of the `control` module.
#[derive(Debug, thiserror::Error)]
pub enum ControlError {
  /// The system's random source could not be read.
  #[error("the system's random source cannot be read: {0}")]
  Random(#[source] std::io::Error),
}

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

/// `POST /api/runs/{id}/control`: the request in `body` for run `id`.
pub(crate) fn post(shared: &Shared, id: &str, body: &[u8]) -> Response {
  let Ok(Body { request }) = serde_json::from_slice::<Body>(body) else {
    return Response::error(400, r#"the body is {"request": "pause" | "resume" | "stop" | "seal"}"#);
  };

  let run = match the_runs::list::resolve(&shared.store, id) {
    Ok(run) => run,
    Err(error) => return crate::api::refusal(&error.into()),
  };

  let observed = match the_runs::live::observe(&shared.store, &run) {
    Ok(observed) => observed,
    Err(error) => return crate::api::refusal(&error.into()),
  };

  if observed.as_ref().is_some_and(|observed| observed.live) {
    return match the_runs::control::send(
      &shared.store,
      &run,
      request,
      Origin::Dashboard,
      shared.limits.control_wait,
    ) {
      Ok(acknowledged) => Response::json(
        200,
        &Did::Acknowledged {
          id: acknowledged.id,
          state: acknowledged.state,
        },
      ),
      Err(error @ RunsError::NotAcknowledged { .. }) => Response::error(504, &error.to_string()),
      Err(error) => crate::api::refusal(&error.into()),
    };
  }

  if shared.claims.holds(&run) {
    return remote(shared, &run, request);
  }

  let stopped = observed
    .as_ref()
    .is_some_and(|observed| matches!(observed.state, State::Stopped | State::Stale | State::Failed));

  if request == Request::Resume && stopped {
    let exe = match &shared.exe {
      Some(exe) => exe.clone(),
      None => match std::env::current_exe() {
        Ok(exe) => exe,
        Err(error) => return Response::error(500, &format!("this binary's path is unknown: {error}")),
      },
    };

    return match shared.children.start(&exe, &run, shared.store.root()) {
      Ok((pid, command)) => Response::json(202, &Did::Started { pid, command }),
      Err(refusal) => refusal,
    };
  }

  Response::error(
    409,
    &format!("run {run} is not live here; only a stopped run is resumed"),
  )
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
