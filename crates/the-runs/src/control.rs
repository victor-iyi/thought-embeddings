//! Pause, resume, stop and seal: a client writes a request with a rising id into the live folder, and the trainer
//! answers it in `status.json`.

use std::fs::{File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use the_store::{Cancel, Key, Store};

use crate::error::{RunsError, io};
use crate::event::Origin;
use crate::live::{self, Live, State};

/// The request file's name inside a live folder.
const CONTROL: &str = "control.json";

/// The lock a client holds inside a live folder from reading the request file until its request is answered.
const CONTROL_LOCK: &str = "control.lock";

/// How often a trainer looks at the request file, at most.
const POLL_EVERY: Duration = Duration::from_millis(100);

/// How long a parked trainer sleeps between two looks.
const PARK_PAUSE: Duration = Duration::from_millis(50);

/// How long a client sleeps between two reads of the status.
const ACK_PAUSE: Duration = Duration::from_millis(20);

/// What a client can ask of a running trainer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Request {
  /// Finish the update, publish a state and a segment, then park.
  Pause,
  /// A parked run continues.
  Resume,
  /// Finish the update, publish a state and a segment, leave.
  Stop,
  /// Publish a state and a segment and go on.
  Seal,
}

/// The request file: the newest request, its id and who sent it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sent {
  /// Rises by one with each request.
  pub id: u64,
  /// What is asked.
  pub request: Request,
  /// Who asks.
  pub from: Origin,
  /// When it was sent, milliseconds since the Unix epoch.
  pub sent_unix_ms: u64,
}

/// What a client got back: the request's id and the run's state once the trainer answered it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Acknowledged {
  /// The request's id.
  pub id: u64,
  /// The state the trainer wrote with its answer.
  pub state: State,
}

/// What a trainer polls between slices: the process's [`Cancel`] and the live area's control file.
#[derive(Debug)]
pub struct Control {
  /// The process's interrupt: a set `Cancel` is a stop.
  cancel: Cancel,
  /// The request file.
  path: PathBuf,
  /// The id of the last request handed out.
  seen: u64,
  /// Who sent it.
  from: Origin,
  /// When the file was last read.
  checked: Option<Instant>,
  /// Whether the cancel has been handed out as a stop.
  cancelled: bool,
}

impl Control {
  /// Starts polling `live`'s request file; requests already there count as answered.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] or [`RunsError::Json`] if a request file exists and cannot be read.
  pub fn new(live: &Live, cancel: Cancel) -> Result<Self, RunsError> {
    let path = live.dir().join(CONTROL);
    let seen = live::read_json::<Sent>(&path)?.map_or(0, |sent| sent.id);

    Ok(Self {
      cancel,
      path,
      seen,
      from: Origin::Cli,
      checked: None,
      cancelled: false,
    })
  }

  /// A pending request, if any. Costs one clock read; looks at the file at most every 100 ms.
  ///
  /// A set [`Cancel`] is handed out once, as [`Request::Stop`] from [`Origin::Signal`]. A request file that does not
  /// read is ignored until it does.
  pub fn poll(&mut self) -> Option<Request> {
    if self.cancel.is_cancelled() && !self.cancelled {
      self.cancelled = true;
      self.from = Origin::Signal;

      return Some(Request::Stop);
    }

    let now = Instant::now();

    if self
      .checked
      .is_some_and(|checked| now.duration_since(checked) < POLL_EVERY)
    {
      return None;
    }

    self.checked = Some(now);
    self.read()
  }

  /// Blocks while parked, until [`Request::Resume`] or [`Request::Stop`] (a set [`Cancel`] included).
  pub fn park(&mut self) -> Request {
    loop {
      if self.cancel.is_cancelled() {
        self.cancelled = true;
        self.from = Origin::Signal;

        return Request::Stop;
      }

      if let Some(request @ (Request::Resume | Request::Stop)) = self.read() {
        return request;
      }

      std::thread::sleep(PARK_PAUSE);
    }
  }

  /// The id of the last request handed out: what the trainer writes as `control_ack` once it has answered.
  #[must_use]
  pub fn seen(&self) -> u64 {
    self.seen
  }

  /// Who sent the last request handed out.
  #[must_use]
  pub fn from(&self) -> Origin {
    self.from
  }

  /// Reads the request file and hands out a request newer than the last one seen.
  fn read(&mut self) -> Option<Request> {
    let sent = live::read_json::<Sent>(&self.path).ok().flatten()?;

    if sent.id <= self.seen {
      return None;
    }

    self.seen = sent.id;
    self.from = sent.from;

    Some(sent.request)
  }
}

/// What a client calls: writes the request and waits up to `wait` for the trainer to acknowledge it in
/// `status.json`.
///
/// # Errors
///
/// [`RunsError::NotLive`] when no process holds the run's lock, [`RunsError::NotAcknowledged`] when the trainer did
/// not answer in time, and [`RunsError::Io`] or [`RunsError::Json`] if a file cannot be read or written.
pub fn request(store: &Store, run: &Key, request: Request, wait: Duration) -> Result<Acknowledged, RunsError> {
  send(store, run, request, Origin::Cli, wait)
}

/// [`request`], naming who asks.
///
/// Clients of one run take turns: each holds the folder's `control.lock` from reading the request file until the
/// trainer answers, so no request overwrites another before the trainer reads it, and two never share an id. A
/// client that waits its whole `wait` for its turn gets [`RunsError::NotAcknowledged`] with id 0: it sent nothing.
///
/// # Errors
///
/// As [`request`].
pub fn send(
  store: &Store,
  run: &Key,
  request: Request,
  from: Origin,
  wait: Duration,
) -> Result<Acknowledged, RunsError> {
  let observed = live::observe(store, run)?;

  if !observed.as_ref().is_some_and(|observed| observed.live) {
    return Err(RunsError::NotLive { run: *run });
  }

  let started = Instant::now();
  let dir = live::folder(store, run)?;
  let Some(_turn) = turn(&dir.join(CONTROL_LOCK), started, wait)? else {
    return Err(RunsError::NotAcknowledged {
      run: *run,
      request,
      id: 0,
      waited_ms: started.elapsed().as_millis(),
    });
  };

  let path = dir.join(CONTROL);
  let previous = live::read_json::<Sent>(&path)?.map_or(0, |sent| sent.id);
  let acknowledged = live::read_status(&dir)?.map_or(0, |status| status.control_ack);

  let sent = Sent {
    id: previous.max(acknowledged) + 1,
    request,
    from,
    sent_unix_ms: live::now_unix_ms(),
  };
  let bytes = serde_json::to_vec(&sent).map_err(crate::error::json(&path))?;
  the_store::write_replacing(&path, &bytes, false)?;

  loop {
    if let Some(status) = live::read_status(&dir)?
      && status.control_ack >= sent.id
    {
      return Ok(Acknowledged {
        id: sent.id,
        state: status.state,
      });
    }

    if started.elapsed() >= wait {
      return Err(RunsError::NotAcknowledged {
        run: *run,
        request,
        id: sent.id,
        waited_ms: started.elapsed().as_millis(),
      });
    }

    std::thread::sleep(ACK_PAUSE);
  }
}

/// Takes the client's turn: the lock on `path`, tried until `wait` has passed since `started`; `None` when it has.
///
/// # Errors
///
/// [`RunsError::Io`] if the lock file cannot be made or locked for a reason other than another client.
fn turn(path: &Path, started: Instant, wait: Duration) -> Result<Option<File>, RunsError> {
  let lock = OpenOptions::new()
    .read(true)
    .write(true)
    .create(true)
    .truncate(false)
    .open(path)
    .map_err(io(path))?;

  loop {
    match lock.try_lock() {
      Ok(()) => return Ok(Some(lock)),
      Err(TryLockError::WouldBlock) if started.elapsed() < wait => std::thread::sleep(ACK_PAUSE),
      Err(TryLockError::WouldBlock) => return Ok(None),
      Err(TryLockError::Error(source)) => {
        return Err(RunsError::Io {
          path: path.to_path_buf(),
          source,
        });
      }
    }
  }
}
