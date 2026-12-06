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
use crate::reader::wake::{Signal, notify, wake};

/// The request file's name inside a live folder.
const CONTROL: &str = "control.json";

/// The lock a client holds inside a live folder from reading the request file until its request is answered.
const CONTROL_LOCK: &str = "control.lock";

/// How often a trainer looks at the request file, at most.
const POLL_EVERY: Duration = Duration::from_millis(100);

// A request or an answer written in this process wakes its waiter at once; these are how soon one written by
// another process is seen.
/// How long a parked trainer waits between two looks at the request file.
const PARK_PAUSE: Duration = Duration::from_millis(50);

/// How long a client waits between two reads of the status, and between two tries for its turn.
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
  /// The run.
  run: Key,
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
  /// The longest wait between two looks while parked: [`PARK_PAUSE`].
  park_pause: Duration,
}

impl Control {
  /// Starts polling `live`'s request file; requests already there count as answered.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] or [`RunsError::Json`] if a request file exists and cannot be read.
  pub fn new(live: &Live, cancel: Cancel) -> Result<Self, RunsError> {
    Self::paced(live, cancel, PARK_PAUSE)
  }

  /// [`new`](Self::new), parked looks at most `park_pause` apart.
  ///
  /// # Errors
  ///
  /// As [`new`](Self::new).
  pub(crate) fn paced(live: &Live, cancel: Cancel, park_pause: Duration) -> Result<Self, RunsError> {
    let path = live.dir().join(CONTROL);
    let seen = live::read_json::<Sent>(&path)?.map_or(0, |sent| sent.id);

    Ok(Self {
      run: *live.run(),
      cancel,
      path,
      seen,
      from: Origin::Cli,
      checked: None,
      cancelled: false,
      park_pause,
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
  ///
  /// A cancel, or a request sent from this process, ends the wait at once; a request from another process is read at
  /// the next timed look, every 50 ms.
  ///
  /// # Panics
  ///
  /// In debug builds, on an async runtime thread: it blocks.
  pub fn park(&mut self) -> Request {
    debug_assert!(
      !the_store::io::on_runtime(),
      "`Control::park` blocks, and this is an async runtime thread"
    );

    let wake = wake(&self.run);

    loop {
      if self.cancel.is_cancelled() {
        self.cancelled = true;
        self.from = Origin::Signal;

        return Request::Stop;
      }

      // Read before the look: a request written after it moves the counter, so the wait cannot sleep through it.
      let seen = wake.seen(Signal::Control);

      if let Some(request @ (Request::Resume | Request::Stop)) = self.read() {
        return request;
      }

      wake.wait(Signal::Control, seen, self.park_pause, &self.cancel);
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
/// Clients of one run take turns: each holds the folder's `control.lock` from reading the request file until this
/// call returns, so two requests never share an id, and none overwrites another while its client still waits. A
/// client that waits its whole `wait` for its turn gets [`RunsError::NotAcknowledged`] with id 0: it sent nothing.
///
/// A trainer of this process that answers wakes the wait at once; the answer of one in another process is read at the
/// next timed read, every 20 ms. With a `wait` of zero the request is written and the status read once.
///
/// The turn ends with the call. A request that timed out, a zero `wait` included, may be replaced by the next client
/// before the trainer reads it; a host that waits for the answer elsewhere keeps the turn with [`send_held`].
///
/// # Errors
///
/// As [`request`].
///
/// # Panics
///
/// In debug builds, on an async runtime thread: it blocks.
pub fn send(
  store: &Store,
  run: &Key,
  request: Request,
  from: Origin,
  wait: Duration,
) -> Result<Acknowledged, RunsError> {
  send_paced(store, run, request, from, wait, ACK_PAUSE)
}

/// [`send`], the status read at most `ack_pause` apart.
///
/// # Errors
///
/// As [`request`].
pub(crate) fn send_paced(
  store: &Store,
  run: &Key,
  request: Request,
  from: Origin,
  wait: Duration,
  ack_pause: Duration,
) -> Result<Acknowledged, RunsError> {
  debug_assert!(
    !the_store::io::on_runtime(),
    "`control::send` blocks, and this is an async runtime thread"
  );

  let started = Instant::now();

  // Taken before the request is written, so an answer written after it is never missed.
  let wake = wake(run);

  // The turn is held to the end of this call.
  let Placed { dir, sent, turn: _turn } = place(store, run, request, from, started, wait)?;

  // Never fired: `send` takes no cancel, and a host that must stop early sends with a short `wait`.
  let never = Cancel::new();

  loop {
    let seen = wake.seen(Signal::Status);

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

    let left = wait.saturating_sub(started.elapsed());
    wake.wait(Signal::Status, seen, ack_pause.min(left), &never);
  }
}

/// A request written for a trainer, its client's turn still held.
///
/// Until it is dropped no other client of the run can write a request, so the trainer's next acknowledgement at or
/// above [`id`](Self::id) answers this one. Dropping it closes the lock file: a file call.
#[derive(Debug)]
pub struct Held {
  /// The request's id.
  id: u64,
  /// The open `control.lock`, kept only to be closed: closing it gives the turn up.
  _turn: File,
}

impl Held {
  /// The request's id: what the trainer writes as `control_ack` once it has answered.
  #[must_use]
  pub fn id(&self) -> u64 {
    self.id
  }
}

/// [`send`] without the wait: writes the request and hands back its id with the client's turn still held.
///
/// The caller waits for the trainer's answer itself (a status whose `control_ack` reached [`Held::id`]) and drops the
/// [`Held`] once it has its answer or gives up. The call never sleeps: with the turn taken by another client it
/// returns [`RunsError::NotAcknowledged`] with id 0, and nothing was sent.
///
/// # Errors
///
/// [`RunsError::NotLive`] when no process holds the run's lock, [`RunsError::NotAcknowledged`] with id 0 when another
/// client holds the turn, and [`RunsError::Io`] or [`RunsError::Json`] if a file cannot be read or written.
///
/// # Panics
///
/// In debug builds, on an async runtime thread: it reads and writes files.
pub fn send_held(store: &Store, run: &Key, request: Request, from: Origin) -> Result<Held, RunsError> {
  debug_assert!(
    !the_store::io::on_runtime(),
    "`control::send_held` reads and writes files, and this is an async runtime thread"
  );

  let Placed { sent, turn, .. } = place(store, run, request, from, Instant::now(), Duration::ZERO)?;

  Ok(Held {
    id: sent.id,
    _turn: turn,
  })
}

/// A request written under its client's turn.
struct Placed {
  /// The run's live folder.
  dir: PathBuf,
  /// What was written.
  sent: Sent,
  /// The open `control.lock`.
  turn: File,
}

/// Takes the client's turn, waiting for it until `wait` has passed since `started`, and writes `request` under it
/// with the next id.
///
/// # Errors
///
/// As [`request`]; [`RunsError::NotAcknowledged`] with id 0 when the turn did not come in time.
fn place(
  store: &Store,
  run: &Key,
  request: Request,
  from: Origin,
  started: Instant,
  wait: Duration,
) -> Result<Placed, RunsError> {
  let observed = live::observe(store, run)?;

  if !observed.as_ref().is_some_and(|observed| observed.live) {
    return Err(RunsError::NotLive { run: *run });
  }

  let dir = live::folder(store, run)?;
  let Some(turn) = turn(&dir.join(CONTROL_LOCK), started, wait)? else {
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
  notify(run, Signal::Control);

  Ok(Placed { dir, sent, turn })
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

#[cfg(test)]
mod tests;
