//! The HTTP/1.1 server: axum on the one async runtime, one task per connection, kept alive. Each connection's I/O is
//! a head gate that reads every request head under one deadline and today's limits; cheap reads run on the store's
//! call lane, heavy ones on the global rayon pool under a few permits; each event stream is a task of its own.
//! [`serve`] starts it over a store; [`Dashboard::stop`] ends it.
//!
//! The server only reads the store: it never produces an artifact, never sets one aside and never takes a run's lock.

pub mod binary;
mod checks;
mod files;
mod gate;
mod handler;
pub mod request;
pub mod response;
mod router;
mod server;

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;
use the_hub::Registry;
use the_io::Flight;
use the_runs::probe::Probe;
use the_store::io::Permits;
use the_store::{Cancel, Key, Store, Tier};

pub use checks::{CONTROL_HEADER, TOKEN_PARAM};
pub use files::CONTROL_TOKEN_PLACEHOLDER;
pub(crate) use handler::{failed, heavy_then};
pub(crate) use router::not_found;
pub use server::{Dashboard, serve};

use crate::api::{Built, Columns, Plans, StoreDisk};
use crate::control::{ControlError, Turns};
use crate::error::DashError;
use crate::ops::{Jobs, Workspace};
use crate::stream::{ClaimsCache, Hub};
use checks::Guard;
use files::Files;

/// The port the server binds unless told otherwise.
pub const DEFAULT_PORT: u16 = 7878;

/// The variable that names the address to bind, read through [`the_store::env_var`].
pub const BIND_ENV: &str = "THE_DASH_BIND";

// A heavy read fans out over the global rayon pool itself, so a few at once keep every core busy; more would only
// queue there, and each one in flight holds its reader's memory.
/// Heavy reads in flight at once by default: the default of [`Limits::workers`].
pub(crate) const HEAVY_READS: usize = 4;

/// The errors of the `http` module.
///
/// # Examples
///
/// ```
/// use the_dash::http::HttpError;
///
/// let error = HttpError::BadBind("localhost:8".to_owned());
///
/// assert!(error.to_string().starts_with("THE_DASH_BIND is `localhost:8`, which is not an IP address"));
/// ```
#[derive(Debug, thiserror::Error)]
pub enum HttpError {
  /// The address could not be bound or read back.
  #[error("cannot serve on {address}")]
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
  #[error("{BIND_ENV} is `{0}`, which is not an IP address; set it to one, such as 127.0.0.1")]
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
  /// Heavy reads in flight at once (chain walks, verify, the store listing).
  pub workers: usize,
  /// How long a connection may take to send its whole request, body included; also how long a kept-alive
  /// connection may stay idle before it is closed.
  pub read_timeout: Duration,
  /// Runs the column store keeps.
  pub column_runs: usize,
  /// Bytes the column store keeps.
  pub column_bytes: usize,
  /// Runs one event stream carries.
  pub stream_runs: usize,
  /// Messages waiting for one stream before it is dropped.
  pub stream_queue: usize,
  /// Bytes of messages waiting for one stream before it is dropped.
  pub stream_bytes: usize,
  /// The widest series reply, in pixels.
  pub px: usize,
  /// How often tier claims are listed, at most.
  pub claims_every: Duration,
  /// How long a control request waits for the trainer's acknowledgement.
  pub control_wait: Duration,
  /// How often the disk holding the store is read, `None` for never. A reading asks the file system that holds the
  /// store for its free space, on a thread of its own, so a slow mount never holds up an answer.
  pub disk_every: Option<Duration>,
  /// Jobs that train nothing, started from the page, running at once; more wait in a queue.
  pub jobs: usize,
  /// Training jobs running at once; `None` for one per device this build trains on. Kept from 1 to
  /// [`crate::ops::TRAINERS`].
  pub trainers: Option<usize>,
  /// How long a job asked to stop (by a cancel or the server's stop) has before its process group is killed.
  pub job_grace: Duration,
}

impl Default for Limits {
  fn default() -> Self {
    Self {
      header_bytes: request::HEAD_LIMIT,
      connections: 64,
      workers: HEAVY_READS,
      read_timeout: Duration::from_secs(10),
      column_runs: 64,
      column_bytes: 256 << 20,
      stream_runs: 32,
      stream_queue: 1 << 10,
      stream_bytes: 16 << 20,
      px: 4096,
      claims_every: Duration::from_secs(30),
      control_wait: Duration::from_secs(30),
      disk_every: Some(Duration::from_secs(30)),
      jobs: crate::ops::JOBS,
      trainers: None,
      job_grace: crate::ops::GRACE,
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
  /// Whether `POST` requests (a run's pause, resume, stop and seal; jobs started and controlled) are served.
  pub control: bool,
  /// The token every request carries in its URL. Off loopback one is always required, and `None` makes one at
  /// start-up; on loopback one is required only when given.
  pub token: Option<String>,
  /// The binary every job runs, a resume of a stopped run included; `None` for this process's own.
  pub exe: Option<PathBuf>,
  /// The tier whose claims are listed and through which a run on another machine is controlled.
  pub tier: Option<Arc<dyn Tier>>,
  /// The model registry; `None` reads the workspace's at each request.
  pub registry: Option<Registry>,
  /// The host's reader of its workspace's catalogue and datasets, for the launch forms and the jobs' checks; `None`
  /// offers none and leaves the names to each command's own checks.
  pub workspace: Option<Arc<dyn Workspace>>,
  /// The remote tier's folder, for the store's sync jobs; `None` when none is configured.
  pub remote: Option<PathBuf>,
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
      .field("workspace", &self.workspace.as_ref().map(|_| "(host)"))
      .field("remote", &self.remote)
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
      workspace: None,
      remote: None,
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

/// Everything the connections, the event streams and the tailer share.
pub(crate) struct Shared {
  /// The store, read only.
  pub(crate) store: Store,
  /// What the host knows.
  pub(crate) host: HostInfo,
  /// The registry given at start-up, if any.
  pub(crate) registry: Option<Registry>,
  /// The tier of claims and remote control.
  pub(crate) tier: Option<Arc<dyn Tier>>,
  /// The binary that resumes a stopped run and runs every job.
  pub(crate) exe: Option<PathBuf>,
  /// The host's reader of its workspace.
  pub(crate) workspace: Option<Arc<dyn Workspace>>,
  /// The remote tier's folder.
  pub(crate) remote: Option<PathBuf>,
  /// The jobs started from the page.
  pub(crate) jobs: Jobs,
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
  /// The turns of control requests to live trainers.
  pub(crate) turns: Turns,
  /// This machine's probe, for the Devices page; made when the page first asks.
  pub(crate) probe: Mutex<Option<Box<dyn Probe>>>,
  /// Set when the server stops.
  pub(crate) stopping: AtomicBool,
  /// Connections open now, event streams included.
  pub(crate) connections: AtomicUsize,
  /// The server's root cancel: fired when it stops, it ends every wait of every request.
  pub(crate) cancel: Cancel,
  /// The heavy reads in flight: [`Limits::workers`] of them at once.
  pub(crate) heavy: Permits,
  /// The view builds in flight, one per run however many requests wait for it.
  pub(crate) views: Flight<Key, Built>,
  /// The plans this store pins, each file read once, shared by the scan and every route that lists plans.
  pub(crate) plans: Mutex<Plans>,
}

/// What the tasks and threads of a server over `store` share, for a server bound to `address`: the state every API
/// answer reads, with no listener, task or stream behind it.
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
  let trainers = crate::ops::trainers(&host.devices, limits.trainers);

  Ok(Shared {
    store: store.clone(),
    host,
    registry: options.registry.clone(),
    tier: options.tier.clone(),
    exe: options.exe.clone(),
    workspace: options.workspace.clone(),
    remote: options.remote.clone(),
    jobs: Jobs::new(trainers, limits.jobs),
    limits,
    disk: StoreDisk::new(store.root(), limits.disk_every),
    files: Files::new(&control_token),
    guard: Guard::new(address, options.control, control_token, url_token),
    columns: Mutex::new(Columns::new(limits.column_runs, limits.column_bytes)),
    hub: Hub::new(limits.stream_queue, limits.stream_bytes),
    claims: ClaimsCache::new(options.tier.clone(), limits.claims_every),
    turns: Turns::default(),
    probe: Mutex::new(None),
    stopping: AtomicBool::new(false),
    connections: AtomicUsize::new(0),
    cancel: Cancel::new(),
    // At least one, so a zero never holds every heavy read for ever.
    heavy: Permits::new(limits.workers.max(1)),
    views: Flight::new(),
    plans: Mutex::new(Plans::default()),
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

/// Counts one open connection for as long as it lives: it moves with the socket, into an event stream's thread too.
pub(crate) struct Open(Arc<Shared>);

impl Open {
  /// Counts one more connection of `shared`.
  pub(crate) fn new(shared: &Arc<Shared>) -> Self {
    shared.connections.fetch_add(1, Ordering::SeqCst);

    Self(Arc::clone(shared))
  }
}

impl Drop for Open {
  fn drop(&mut self) {
    self.0.connections.fetch_sub(1, Ordering::SeqCst);
  }
}

#[cfg(test)]
mod tests;
