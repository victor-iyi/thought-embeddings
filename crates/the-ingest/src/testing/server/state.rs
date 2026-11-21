//! What a [`Server`](super::Server) shares between its connections: the settings a test may change between requests,
//! and the counters a test reads back.

use std::collections::BTreeMap;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How often a silent connection looks for its client leaving.
const SILENT_POLL: Duration = Duration::from_millis(10);

/// What the server counted, read with [`Server::counts`](super::Server::counts).
///
/// Counts only grow, except `in_flight`, so a test reads them before and after.
///
/// # Examples
///
/// ```
/// use std::io::{Read as _, Write as _};
/// use std::net::TcpStream;
///
/// use the_ingest::testing::Server;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let server = Server::files([("a.txt", "abc")])?;
/// let mut stream = TcpStream::connect(server.address().trim_start_matches("http://"))?;
///
/// stream.write_all(b"GET /a.txt HTTP/1.1\r\nhost: h\r\n\r\n")?;
/// stream.read_to_end(&mut Vec::new())?;
///
/// let counts = server.counts();
/// assert_eq!((counts.requests, counts.connections, counts.bytes_sent), (1, 1, 3));
/// assert_eq!(counts.most_in_flight_per_path["/a.txt"], 1);
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Counts {
  /// Request heads read, on any connection.
  pub requests: u64,
  /// TCP connections accepted.
  pub connections: u64,
  /// Body bytes written (`body` and `rest` of each reply), never a head; a write that failed is not counted.
  pub bytes_sent: u64,
  /// Requests whose head was read and whose reply has not ended, delay and silence included.
  pub in_flight: u64,
  /// The most requests in flight at once.
  pub most_in_flight: u64,
  /// The most requests in flight at once for each path, with any `?query` cut off.
  pub most_in_flight_per_path: BTreeMap<String, u64>,
}

/// Requests in flight now and the most there were, in all and per path.
#[derive(Debug, Default)]
struct Flight {
  /// In flight now.
  now: u64,
  /// The most at once.
  most: u64,
  /// In flight now, by path.
  now_by_path: BTreeMap<String, u64>,
  /// The most at once, by path.
  most_by_path: BTreeMap<String, u64>,
}

/// How a silent request ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Silence {
  /// Silent mode was lifted: the request is answered as usual.
  Lifted,
  /// The hold ran out, or the client left: nothing is sent.
  Over,
}

/// The settings and counters one server's connections share.
///
/// A setting is an atomic a test changes between requests; a connection reads it when it needs it. Only a silent
/// connection waits on a setting, on a condition the setter notifies.
#[derive(Debug)]
pub(super) struct State {
  /// What a reply waits before it is sent, in nanoseconds.
  delay: AtomicU64,
  /// Whether requests go unanswered.
  silent: AtomicBool,
  /// How long silence lasts, in nanoseconds; `u64::MAX` for as long as the client stays and the mode is on.
  hold: AtomicU64,
  /// Whether a connection serves another request after a reply with a declared length.
  keep_alive: AtomicBool,
  /// Held by a silent connection while it checks the mode, and by the setter before it notifies.
  gate: Mutex<()>,
  /// Notified when silent mode changes.
  changed: Condvar,
  /// Connections accepted.
  connections: AtomicU64,
  /// Body bytes written.
  bytes: AtomicU64,
  /// Requests in flight.
  flight: Mutex<Flight>,
}

/// Marks a request in flight until dropped, so every way out of a connection ends it.
pub(super) struct InFlight<'a> {
  /// The counters it leaves.
  state: &'a State,
  /// The path it counted under.
  path: String,
}

impl Drop for InFlight<'_> {
  fn drop(&mut self) {
    let mut flight = self.state.flight();

    flight.now = flight.now.saturating_sub(1);

    if let Some(now) = flight.now_by_path.get_mut(&self.path) {
      *now = now.saturating_sub(1);
    }
  }
}

impl State {
  /// A fresh state: no delay, not silent, no hold, no keep-alive, nothing counted.
  pub(super) fn new() -> Self {
    Self {
      delay: AtomicU64::new(0),
      silent: AtomicBool::new(false),
      hold: AtomicU64::new(u64::MAX),
      keep_alive: AtomicBool::new(false),
      gate: Mutex::new(()),
      changed: Condvar::new(),
      connections: AtomicU64::new(0),
      bytes: AtomicU64::new(0),
      flight: Mutex::new(Flight::default()),
    }
  }

  /// Sets what a reply waits before it is sent.
  pub(super) fn set_delay(&self, delay: Duration) {
    self.delay.store(nanos(delay), Ordering::SeqCst);
  }

  /// What a reply waits before it is sent.
  pub(super) fn delay(&self) -> Duration {
    Duration::from_nanos(self.delay.load(Ordering::SeqCst))
  }

  /// Turns silent mode on or off and wakes every silent connection to look.
  pub(super) fn set_silent(&self, silent: bool) {
    self.silent.store(silent, Ordering::SeqCst);

    // Taking the gate first means a connection that has just seen the mode on is already waiting, not about to.
    let _gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);
    self.changed.notify_all();
  }

  /// Bounds silence: after `hold` a silent connection closes with nothing sent; `None` holds without end.
  pub(super) fn set_hold(&self, hold: Option<Duration>) {
    self.hold.store(hold.map_or(u64::MAX, nanos), Ordering::SeqCst);
  }

  /// Sets whether a connection serves more than one request.
  pub(super) fn set_keep_alive(&self, keep_alive: bool) {
    self.keep_alive.store(keep_alive, Ordering::SeqCst);
  }

  /// Whether a connection serves more than one request.
  pub(super) fn keep_alive(&self) -> bool {
    self.keep_alive.load(Ordering::SeqCst)
  }

  /// Counts an accepted connection.
  pub(super) fn connected(&self) {
    self.connections.fetch_add(1, Ordering::SeqCst);
  }

  /// Counts body bytes that were written.
  pub(super) fn sent(&self, bytes: usize) {
    self
      .bytes
      .fetch_add(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::SeqCst);
  }

  /// Takes back bytes counted by [`State::sent`] that were not written after all.
  pub(super) fn unsent(&self, bytes: usize) {
    self
      .bytes
      .fetch_sub(u64::try_from(bytes).unwrap_or(u64::MAX), Ordering::SeqCst);
  }

  /// Marks a request for `target` (its path and perhaps a query) in flight until the returned guard is dropped.
  pub(super) fn begin(&self, target: &str) -> InFlight<'_> {
    let path = target.split('?').next().unwrap_or(target).to_owned();
    let mut flight = self.flight();

    flight.now += 1;
    flight.most = flight.most.max(flight.now);

    let now = {
      let now = flight.now_by_path.entry(path.clone()).or_default();
      *now += 1;
      *now
    };

    let most = flight.most_by_path.entry(path.clone()).or_default();
    *most = (*most).max(now);

    InFlight { state: self, path }
  }

  /// Whether requests go unanswered now.
  pub(super) fn is_silent(&self) -> bool {
    self.silent.load(Ordering::SeqCst)
  }

  /// Keeps `stream` open and unanswered until silent mode is lifted, the hold runs out or the client leaves.
  ///
  /// The wait is on the condition [`State::set_silent`] notifies, for at most [`SILENT_POLL`] at a time: between
  /// waits the connection looks whether its client has closed it.
  pub(super) fn stay_silent(&self, stream: &TcpStream) -> Silence {
    let hold = self.hold.load(Ordering::SeqCst);
    let deadline = (hold != u64::MAX).then(|| Instant::now() + Duration::from_nanos(hold));
    let mut gate = self.gate.lock().unwrap_or_else(PoisonError::into_inner);

    loop {
      if !self.is_silent() {
        return Silence::Lifted;
      }

      let wait = match deadline {
        Some(deadline) => match deadline.checked_duration_since(Instant::now()) {
          Some(left) => left.min(SILENT_POLL),
          None => return Silence::Over,
        },
        None => SILENT_POLL,
      };

      gate = self
        .changed
        .wait_timeout(gate, wait)
        .unwrap_or_else(PoisonError::into_inner)
        .0;

      if client_left(stream) {
        return Silence::Over;
      }
    }
  }

  /// Everything counted so far; `requests` is filled in by the caller, which holds the log of requests.
  pub(super) fn counts(&self, requests: u64) -> Counts {
    let flight = self.flight();

    Counts {
      requests,
      connections: self.connections.load(Ordering::SeqCst),
      bytes_sent: self.bytes.load(Ordering::SeqCst),
      in_flight: flight.now,
      most_in_flight: flight.most,
      most_in_flight_per_path: flight.most_by_path.clone(),
    }
  }

  /// The in-flight counters; a panic elsewhere never leaves them half updated.
  fn flight(&self) -> MutexGuard<'_, Flight> {
    self.flight.lock().unwrap_or_else(PoisonError::into_inner)
  }
}

/// A duration in nanoseconds, saturating below the value that means "none".
fn nanos(duration: Duration) -> u64 {
  u64::try_from(duration.as_nanos()).map_or(u64::MAX - 1, |nanos| nanos.min(u64::MAX - 1))
}

/// Whether the client has closed `stream`: a read that would block means it is still there, and one that returns
/// nothing means it left.
fn client_left(stream: &TcpStream) -> bool {
  if stream.set_nonblocking(true).is_err() {
    return true;
  }

  let left = match stream.peek(&mut [0_u8; 1]) {
    Ok(read) => read == 0,
    Err(error) => error.kind() != std::io::ErrorKind::WouldBlock,
  };

  // Back to blocking, so the reply that follows a lifted silence is written whole.
  left || stream.set_nonblocking(false).is_err()
}
