//! The hand-written HTTP/1.1 server: one acceptor, a bounded pool of workers, event streams on their own threads, and
//! the request checks. [`serve`] starts it over a store; [`Dashboard::stop`] ends it.
//!
//! The server only reads the store: it never produces an artifact, never sets one aside and never takes a run's lock.

mod checks;
mod files;
pub mod request;
pub mod response;
mod router;

use std::net::{IpAddr, Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use serde::Serialize;
use the_hub::Registry;
use the_runs::probe::Probe;
use the_store::{Store, Tier};

pub use checks::{CONTROL_HEADER, TOKEN_PARAM};
pub use files::CONTROL_TOKEN_PLACEHOLDER;
pub(crate) use router::not_found;

use crate::api::{Columns, StoreDisk};
use crate::control::{Children, ControlError};
use crate::error::DashError;
use crate::stream::{ClaimsCache, Hub, Tailer};
use checks::Guard;
use files::Files;

/// The port the server binds unless told otherwise.
pub const DEFAULT_PORT: u16 = 7878;

/// The variable that names the address to bind, read through [`the_store::env_var`].
pub const BIND_ENV: &str = "THE_DASH_BIND";

/// The errors of the `http` module.
#[derive(Debug, thiserror::Error)]
pub enum HttpError {
  /// The address could not be bound or read back.
  #[error("cannot serve on {address}: {source}")]
  Bind {
    /// The address asked for.
    address: String,
    /// What the system said.
    #[source]
    source: std::io::Error,
  },
  /// A thread of the server could not start or did not end cleanly.
  #[error("a thread of the server failed: {0}")]
  Thread(String),
  /// `THE_DASH_BIND` does not hold an IP address.
  #[error("{BIND_ENV} is `{0}`, which is not an IP address")]
  BadBind(String),
}

/// What the host knows that this crate must not compute: built backends, devices and the parts list, as JSON.
#[derive(Clone, Debug, Default, Serialize)]
pub struct HostInfo {
  /// The host's version.
  pub version: String,
  /// The backends this binary was built with.
  pub built: serde_json::Value,
  /// The devices the host sees.
  pub devices: serde_json::Value,
  /// The parts by slot, with their fields, defaults, versions and capabilities; datasets and experiments when the
  /// host lists them.
  pub parts: serde_json::Value,
  /// The numerics epoch this host keys trained artifacts by; every run keyed by another shows as foreign. `None`
  /// marks no run.
  pub numerics: Option<String>,
}

/// What the server holds to and what a client may make it keep.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
  /// Request head bytes.
  pub header_bytes: usize,
  /// Open connections, event streams included.
  pub connections: usize,
  /// Worker threads.
  pub workers: usize,
  /// How long a connection may take to send its whole request, body included.
  pub read_timeout: Duration,
  /// Runs the column store keeps.
  pub column_runs: usize,
  /// Bytes the column store keeps.
  pub column_bytes: usize,
  /// Runs one event stream carries.
  pub stream_runs: usize,
  /// Messages waiting for one stream before it is dropped.
  pub stream_queue: usize,
  /// The widest series reply, in pixels.
  pub px: usize,
  /// Children started to resume runs, at once.
  pub children: usize,
  /// How often tier claims are listed, at most.
  pub claims_every: Duration,
  /// How long a control request waits for the trainer's acknowledgement.
  pub control_wait: Duration,
  /// How often the disk holding the store is read, `None` for never. A reading asks the file system that holds the
  /// store for its free space, on a thread of its own, so a slow mount never holds up an answer.
  pub disk_every: Option<Duration>,
}

impl Default for Limits {
  fn default() -> Self {
    Self {
      header_bytes: request::HEAD_LIMIT,
      connections: 64,
      workers: 16,
      read_timeout: Duration::from_secs(10),
      column_runs: 64,
      column_bytes: 256 << 20,
      stream_runs: 32,
      stream_queue: 1 << 10,
      px: 4096,
      children: 4,
      claims_every: Duration::from_secs(30),
      control_wait: Duration::from_secs(30),
      disk_every: Some(Duration::from_secs(30)),
    }
  }
}

/// How to serve.
#[derive(Clone)]
pub struct DashOptions {
  /// The address to bind.
  pub bind: IpAddr,
  /// The port; 0 for a free one.
  pub port: u16,
  /// Whether `POST` requests (pause, resume, stop, seal) are served.
  pub control: bool,
  /// The token every request carries in its URL. Off loopback one is always required, and `None` makes one at
  /// start-up; on loopback one is required only when given.
  pub token: Option<String>,
  /// The binary that resumes a stopped run as a child; `None` for this process's own.
  pub exe: Option<PathBuf>,
  /// The tier whose claims are listed and through which a run on another machine is controlled.
  pub tier: Option<Arc<dyn Tier>>,
  /// The model registry; `None` reads the workspace's at each request.
  pub registry: Option<Registry>,
  /// The limits.
  pub limits: Limits,
}

impl std::fmt::Debug for DashOptions {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("DashOptions")
      .field("bind", &self.bind)
      .field("port", &self.port)
      .field("control", &self.control)
      .field("token", &self.token.as_ref().map(|_| "(set)"))
      .field("exe", &self.exe)
      .field("tier", &self.tier.as_ref().map(|tier| tier.describe()))
      .field("limits", &self.limits)
      .finish_non_exhaustive()
  }
}

impl Default for DashOptions {
  fn default() -> Self {
    Self {
      bind: IpAddr::V4(Ipv4Addr::LOCALHOST),
      port: DEFAULT_PORT,
      control: true,
      token: None,
      exe: None,
      tier: None,
      registry: None,
      limits: Limits::default(),
    }
  }
}

impl DashOptions {
  /// The defaults with the address `THE_DASH_BIND` names, if set; control is on only on loopback.
  ///
  /// # Errors
  ///
  /// [`HttpError::BadBind`] when the variable does not hold an IP address.
  pub fn from_env() -> Result<Self, HttpError> {
    let mut options = Self::default();

    if let Some(bind) = the_store::env_var(BIND_ENV) {
      let text = bind.to_string_lossy().into_owned();
      options.bind = text.parse().map_err(|_| HttpError::BadBind(text))?;
      options.control = options.bind.is_loopback();
    }

    Ok(options)
  }
}

/// Everything the workers, the event streams and the tailer share.
pub(crate) struct Shared {
  /// The store, read only.
  pub(crate) store: Store,
  /// What the host knows.
  pub(crate) host: HostInfo,
  /// The registry given at start-up, if any.
  pub(crate) registry: Option<Registry>,
  /// The tier of claims and remote control.
  pub(crate) tier: Option<Arc<dyn Tier>>,
  /// The binary that resumes a stopped run.
  pub(crate) exe: Option<PathBuf>,
  /// The limits.
  pub(crate) limits: Limits,
  /// The disk the store is on, `None` when it is never read.
  pub(crate) disk: Option<StoreDisk>,
  /// The request checks.
  pub(crate) guard: Guard,
  /// The embedded files.
  pub(crate) files: Files,
  /// The series of recently read runs.
  pub(crate) columns: Mutex<Columns>,
  /// The event streams.
  pub(crate) hub: Hub,
  /// Tier claims, listed on their own timer.
  pub(crate) claims: ClaimsCache,
  /// Children that resume stopped runs.
  pub(crate) children: Children,
  /// This machine's probe, for the Devices page; made when the page first asks.
  pub(crate) probe: Mutex<Option<Box<dyn Probe>>>,
  /// Set when the server stops.
  pub(crate) stopping: AtomicBool,
  /// Connections open now.
  pub(crate) connections: AtomicUsize,
}

/// A running server.
pub struct Dashboard {
  /// The address it is bound to.
  address: SocketAddr,
  /// The URL to open, with the token off loopback.
  url: String,
  /// What its threads share.
  shared: Arc<Shared>,
  /// The acceptor.
  acceptor: Option<JoinHandle<()>>,
  /// The workers.
  workers: Vec<JoinHandle<()>>,
  /// The tailer.
  tailer: Option<Tailer>,
}

impl std::fmt::Debug for Dashboard {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_struct("Dashboard")
      .field("address", &self.address)
      .finish_non_exhaustive()
  }
}

impl Dashboard {
  /// The URL to open: the bound address, with the token off loopback.
  #[must_use]
  pub fn url(&self) -> &str {
    &self.url
  }

  /// The bound address.
  #[must_use]
  pub fn address(&self) -> SocketAddr {
    self.address
  }

  /// The start-up control token every `POST` carries; the served page holds it. Never printed or logged.
  #[must_use]
  pub fn control_token(&self) -> &str {
    self.shared.guard.control_token()
  }

  /// Stops accepting, ends every event stream, and waits for the workers and the tailer.
  ///
  /// # Errors
  ///
  /// [`HttpError::Thread`] when a thread of the server panicked.
  pub fn stop(mut self) -> Result<(), DashError> {
    self.halt()
  }

  /// What [`Dashboard::stop`] and dropping do.
  fn halt(&mut self) -> Result<(), DashError> {
    self.shared.stopping.store(true, Ordering::SeqCst);
    self.shared.hub.close();

    // The acceptor waits in `accept`: one connection wakes it, and it sees the flag.
    let _ = TcpStream::connect_timeout(&wake_address(self.address), Duration::from_secs(1));

    let mut failed = Vec::new();

    if let Some(acceptor) = self.acceptor.take()
      && acceptor.join().is_err()
    {
      failed.push("the acceptor");
    }

    for worker in self.workers.drain(..) {
      if worker.join().is_err() {
        failed.push("a worker");
      }
    }

    if let Some(tailer) = self.tailer.take() {
      tailer.stop()?;
    }

    if failed.is_empty() {
      Ok(())
    } else {
      Err(HttpError::Thread(format!("{} panicked", failed.join(", "))).into())
    }
  }
}

impl Drop for Dashboard {
  fn drop(&mut self) {
    if self.acceptor.is_some() {
      let _ = self.halt();
    }
  }
}

/// The address the acceptor is woken through: a connection to the bound port on loopback when bound to every
/// address.
fn wake_address(address: SocketAddr) -> SocketAddr {
  if address.ip().is_unspecified() {
    SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), address.port())
  } else {
    address
  }
}

/// Serves `store` on the address `options` names and returns at once; the server runs until
/// [`Dashboard::stop`].
///
/// # Errors
///
/// [`HttpError::Bind`] when the address cannot be bound, [`HttpError::Thread`] when a thread cannot start, and
/// the control module's error when the system's random source cannot be read.
pub fn serve(store: &Store, host: HostInfo, options: &DashOptions) -> Result<Dashboard, DashError> {
  let wanted = SocketAddr::new(options.bind, options.port);
  let bind_error = |source| HttpError::Bind {
    address: wanted.to_string(),
    source,
  };
  let listener = TcpListener::bind(wanted).map_err(bind_error)?;
  let address = listener.local_addr().map_err(bind_error)?;

  let shared = Arc::new(shared(store, host, options, address)?);
  let url = match shared.guard.url_token() {
    Some(token) => format!("http://{address}/?{TOKEN_PARAM}={token}"),
    None => format!("http://{address}/"),
  };
  let limits = options.limits;

  let tailer = Tailer::start(Arc::clone(&shared))?;
  let (jobs, queue) = sync_channel::<TcpStream>(limits.connections);
  let queue = Arc::new(Mutex::new(queue));
  let mut workers = Vec::with_capacity(limits.workers);

  for index in 0..limits.workers {
    let shared = Arc::clone(&shared);
    let queue = Arc::clone(&queue);
    let worker = std::thread::Builder::new()
      .name(format!("the-dash-worker-{index}"))
      .spawn(move || work(&shared, &queue))
      .map_err(|error| HttpError::Thread(error.to_string()))?;

    workers.push(worker);
  }

  let acceptor = {
    let shared = Arc::clone(&shared);

    std::thread::Builder::new()
      .name("the-dash-acceptor".to_owned())
      .spawn(move || accept(&listener, &shared, &jobs))
      .map_err(|error| HttpError::Thread(error.to_string()))?
  };

  tracing::info!(%address, "the dashboard is serving");

  Ok(Dashboard {
    address,
    url,
    shared,
    acceptor: Some(acceptor),
    workers,
    tailer: Some(tailer),
  })
}

/// What the threads of a server over `store` share, for a server bound to `address`: the state every API answer
/// reads, with no listener, thread or stream behind it.
///
/// # Errors
///
/// The control module's error when the system's random source cannot be read.
pub(crate) fn shared(
  store: &Store,
  host: HostInfo,
  options: &DashOptions,
  address: SocketAddr,
) -> Result<Shared, DashError> {
  let control_token = crate::control::token()?;
  let url_token = url_token(address, options.token.as_deref())?;
  let limits = options.limits;

  Ok(Shared {
    store: store.clone(),
    host,
    registry: options.registry.clone(),
    tier: options.tier.clone(),
    exe: options.exe.clone(),
    limits,
    disk: StoreDisk::new(store.root(), limits.disk_every),
    files: Files::new(&control_token),
    guard: Guard::new(address, options.control, control_token, url_token),
    columns: Mutex::new(Columns::new(limits.column_runs, limits.column_bytes)),
    hub: Hub::new(limits.stream_queue),
    claims: ClaimsCache::new(options.tier.clone(), limits.claims_every),
    children: Children::new(limits.children),
    probe: Mutex::new(None),
    stopping: AtomicBool::new(false),
    connections: AtomicUsize::new(0),
  })
}

/// The token every request must carry in its URL: the one given, else a new one off loopback, else none.
///
/// # Errors
///
/// The control module's error when the system's random source cannot be read.
fn url_token(address: SocketAddr, given: Option<&str>) -> Result<Option<String>, ControlError> {
  match given {
    Some(token) => Ok(Some(token.to_owned())),
    None if address.ip().is_loopback() => Ok(None),
    None => crate::control::token().map(Some),
  }
}

/// Counts one open connection for as long as it lives.
pub(crate) struct Open(Arc<Shared>);

impl Drop for Open {
  fn drop(&mut self) {
    self.0.connections.fetch_sub(1, Ordering::SeqCst);
  }
}

/// The acceptor: hands each connection to the pool, or refuses it with 503 past the connection limit.
fn accept(listener: &TcpListener, shared: &Arc<Shared>, jobs: &SyncSender<TcpStream>) {
  for stream in listener.incoming() {
    if shared.stopping.load(Ordering::SeqCst) {
      break;
    }

    let Ok(stream) = stream else { continue };

    if shared.connections.load(Ordering::SeqCst) >= shared.limits.connections {
      refuse(stream);
      continue;
    }

    shared.connections.fetch_add(1, Ordering::SeqCst);

    match jobs.try_send(stream) {
      Ok(()) => {}
      Err(TrySendError::Full(stream) | TrySendError::Disconnected(stream)) => {
        shared.connections.fetch_sub(1, Ordering::SeqCst);
        refuse(stream);
      }
    }
  }
}

/// Answers 503 and closes.
fn refuse(mut stream: TcpStream) {
  let _ = stream.set_write_timeout(Some(Duration::from_secs(1)));
  let _ =
    response::Response::error(503, "the server holds as many connections as it allows").write_to(&mut stream, true);
  let _ = stream.shutdown(Shutdown::Both);
}

/// A worker: takes connections off the queue until it closes.
fn work(shared: &Arc<Shared>, queue: &Mutex<Receiver<TcpStream>>) {
  loop {
    let next = crate::locked(queue).recv();
    let Ok(stream) = next else { return };
    let open = Open(Arc::clone(shared));

    router::handle(shared, stream, open);
  }
}

#[cfg(test)]
mod tests {
  use std::net::SocketAddr;

  use super::url_token;

  #[test]
  fn off_loopback_a_url_token_is_always_made_and_on_loopback_only_when_given() -> Result<(), Box<dyn std::error::Error>>
  {
    let away: SocketAddr = "192.0.2.7:7878".parse()?;
    let unspecified: SocketAddr = "0.0.0.0:7878".parse()?;
    let here: SocketAddr = "127.0.0.1:7878".parse()?;

    assert_eq!(
      url_token(away, None)?.map(|token| token.len()),
      Some(32),
      "128 bits as hex"
    );
    assert!(url_token(unspecified, None)?.is_some(), "every address is not loopback");
    assert_eq!(url_token(here, None)?, None);
    assert_eq!(url_token(here, Some("given"))?.as_deref(), Some("given"));

    Ok(())
  }
}
