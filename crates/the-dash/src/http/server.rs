//! The server's life: [`serve`] binds, starts the tailer and spawns one task on the one runtime that runs axum over
//! the gate's listener; [`Dashboard::stop`] fires the server's cancel, closes the streams and waits for that task.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::Router;
use axum::serve::Listener;
use the_store::{Cancel, Store};
use tokio::io::AsyncWriteExt as _;
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

use super::gate::{Conn, Gate};
use super::response::Response;
use super::{DashOptions, HostInfo, HttpError, Open, Shared, TOKEN_PARAM, handler, shared};
use crate::error::DashError;
use crate::stream::Tailer;

/// How long [`Dashboard::stop`] waits for the answers in flight before it aborts the server's task.
const STOP_WAIT: Duration = Duration::from_secs(10);

/// How long writing a refusal may take: the 503 past the connection limit, or the gate's own refusals.
pub(super) const REFUSE_WAIT: Duration = Duration::from_secs(1);

/// How long the listener rests after an accept fails for a reason other than the peer, such as no file left.
const ACCEPT_REST: Duration = Duration::from_millis(100);

/// A running server.
pub struct Dashboard {
  /// The address it is bound to.
  address: SocketAddr,
  /// The URL to open, with the token off loopback.
  url: String,
  /// What its tasks and threads share.
  shared: Arc<Shared>,
  /// The task that accepts and serves every connection.
  task: Option<JoinHandle<()>>,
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

  /// Stops every job, then the server: admits no job from now on, drops the queued ones, asks each running one to
  /// stop (a training job through its run's own stop, so it saves a state; any other with SIGTERM, which the binary
  /// honours at its next checkpoint), waits up to [`crate::Limits::job_grace`] for them and kills what is left. Then
  /// it ends every event stream and idle connection, lets the answers in flight finish, and stops the tailer.
  ///
  /// It waits for the server's task at most 10 s, then aborts it with a warning. On a thread that must not block (a
  /// runtime worker or a rayon thread) it sends each job SIGTERM, leaves the kill after the grace to the runtime, and
  /// stops the server without waiting, saying so.
  ///
  /// # Errors
  ///
  /// [`HttpError::Thread`] when the server's task panicked, or when this thread may not wait and the server was
  /// stopped without waiting for it; the tailer's error when its thread panicked.
  pub fn stop(mut self) -> Result<(), DashError> {
    self.halt()
  }

  /// What [`Dashboard::stop`] and dropping do.
  fn halt(&mut self) -> Result<(), DashError> {
    // The jobs stop before the server: a job outliving it would write to pipes nothing reads.
    if self.task.is_some() {
      let shared = Arc::clone(&self.shared);

      if let Err(refused) = the_io::block_on(async move { crate::ops::shutdown(&shared).await }, &Cancel::new()) {
        tracing::warn!(%refused, "the jobs could not be waited for here; each was sent SIGTERM");
        crate::ops::stop_now(&self.shared);
      }
    }

    self.shared.stopping.store(true, Ordering::SeqCst);
    self.shared.cancel.cancel();
    self.shared.hub.close();

    let Some(task) = self.task.take() else {
      return Ok(());
    };
    let abort = task.abort_handle();
    let waited = the_io::block_on(
      async move { tokio::time::timeout(STOP_WAIT, task).await },
      &Cancel::new(),
    );

    let failed = match waited {
      Ok(Ok(Ok(()))) => None,
      Ok(Ok(Err(joined))) => joined.is_panic().then(|| "the server's task panicked".to_owned()),
      Ok(Err(_)) => {
        abort.abort();
        tracing::warn!(
          ?STOP_WAIT,
          "the dashboard's answers did not end in time; its task was aborted"
        );

        None
      }
      Err(refused) => {
        // The tailer sees `stopping` and leaves on its own; dropping it waits for nothing.
        drop(self.tailer.take());

        return Err(HttpError::Thread(format!("the server was stopped but not waited for: {refused}")).into());
      }
    };

    if let Some(tailer) = self.tailer.take() {
      tailer.stop()?;
    }

    match failed {
      Some(failed) => Err(HttpError::Thread(failed).into()),
      None => Ok(()),
    }
  }
}

impl Drop for Dashboard {
  fn drop(&mut self) {
    if self.task.is_some() {
      let _ = self.halt();
    }
  }
}

/// Serves `store` on the address `options` names and returns at once; the server runs until
/// [`Dashboard::stop`].
///
/// # Errors
///
/// [`HttpError::Bind`] when the address cannot be bound, [`HttpError::Thread`] when the runtime or a thread cannot
/// start, and the control module's error when the system's random source cannot be read.
pub fn serve(store: &Store, host: HostInfo, options: &DashOptions) -> Result<Dashboard, DashError> {
  let wanted = SocketAddr::new(options.bind, options.port);
  let bind_error = |source| HttpError::Bind {
    address: wanted.to_string(),
    source,
  };
  let listener = std::net::TcpListener::bind(wanted).map_err(bind_error)?;
  let address = listener.local_addr().map_err(bind_error)?;
  listener.set_nonblocking(true).map_err(bind_error)?;

  let shared = Arc::new(shared(store, host, options, address)?);
  let url = match shared.guard.url_token() {
    Some(token) => format!("http://{address}/?{TOKEN_PARAM}={token}"),
    None => format!("http://{address}/"),
  };

  let runtime = the_io::try_runtime().map_err(|error| HttpError::Thread(the_store::WithCauses(&error).to_string()))?;
  let tailer = Tailer::start(Arc::clone(&shared))?;
  let task = runtime.spawn(run(listener, Arc::clone(&shared)));

  tracing::info!(%address, "the dashboard is serving");

  Ok(Dashboard {
    address,
    url,
    shared,
    task: Some(task),
    tailer: Some(tailer),
  })
}

/// The server's task: axum over the gate's listener until the server's cancel fires, then until the answers in
/// flight end.
async fn run(listener: std::net::TcpListener, shared: Arc<Shared>) {
  let listener = match TcpListener::from_std(listener) {
    Ok(listener) => listener,
    Err(error) => {
      tracing::warn!(%error, "the dashboard's socket could not join the runtime");
      return;
    }
  };

  let cancel = shared.cancel.clone();
  let app = Router::new()
    .fallback(handler::handle)
    .with_state(Arc::clone(&shared))
    .into_make_service_with_connect_info::<Conn>();
  let gates = Gates { listener, shared };

  let served = axum::serve(gates, app)
    .with_graceful_shutdown(async move { cancel.cancelled().await })
    .await;

  if let Err(error) = served {
    tracing::warn!(%error, "the dashboard's server ended with an error");
  }
}

/// The listener: each accepted socket gets `TCP_NODELAY`, is counted, and becomes a [`Gate`]; past the connection
/// limit it is answered 503 and closed.
pub(super) struct Gates {
  /// The bound socket.
  pub(super) listener: TcpListener,
  /// What every connection shares.
  pub(super) shared: Arc<Shared>,
}

impl Listener for Gates {
  type Io = Gate;
  type Addr = SocketAddr;

  async fn accept(&mut self) -> (Gate, SocketAddr) {
    loop {
      let (stream, peer) = match self.listener.accept().await {
        Ok(accepted) => accepted,
        Err(error) => {
          // A peer that left before its accept is nobody's concern; anything else (no file left) is waited out.
          if !matches!(
            error.kind(),
            std::io::ErrorKind::ConnectionAborted | std::io::ErrorKind::ConnectionReset
          ) {
            tracing::warn!(%error, "the dashboard could not accept a connection");
            tokio::time::sleep(ACCEPT_REST).await;
          }

          continue;
        }
      };

      if let Err(error) = stream.set_nodelay(true) {
        tracing::debug!(%error, "TCP_NODELAY could not be set");
      }

      if self.shared.connections.load(Ordering::SeqCst) >= self.shared.limits.connections {
        tokio::spawn(refuse(stream));
        continue;
      }

      let open = Open::new(&self.shared);

      return (Gate::new(stream, Arc::clone(&self.shared), open), peer);
    }
  }

  fn local_addr(&self) -> std::io::Result<SocketAddr> {
    self.listener.local_addr()
  }
}

/// Answers 503 and closes, within [`REFUSE_WAIT`].
async fn refuse(mut stream: TcpStream) {
  let mut bytes = Vec::new();
  let _ = Response::error(503, "the server holds as many connections as it allows").write_to(&mut bytes, true);

  let _ = tokio::time::timeout(REFUSE_WAIT, async move {
    stream.write_all(&bytes).await?;
    stream.shutdown().await
  })
  .await;
}
