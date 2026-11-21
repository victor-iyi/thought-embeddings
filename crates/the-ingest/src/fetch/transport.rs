//! The transport under the client: one exchange and its body, the HTTP pool, the words a failed request is told in,
//! and the task a public async call runs its work in.

use std::future::Future;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use reqwest::header::{HeaderName, RETRY_AFTER};
use the_adapter::IngestError;
use the_io::IoError;
use the_store::Cancel;
use the_store::io::Permit;
use tokio::task::JoinHandle;

use super::fetch_error;
use super::retry::Failure;
use crate::net::{CONNECT_TIMEOUT, IDLE_PER_HOST, USER_AGENT, from_io};

/// One request's reply while its body is read, holding its `Class::NETWORK` permit.
pub(crate) struct Exchange {
  /// The reply.
  pub(crate) response: reqwest::Response,
  /// Released when the exchange ends.
  _permit: Permit<'static>,
}

impl Exchange {
  /// The exchange of `response`, holding `permit` until it is dropped.
  pub(crate) const fn new(response: reqwest::Response, permit: Permit<'static>) -> Self {
    Self {
      response,
      _permit: permit,
    }
  }

  /// The reply's status code.
  pub(crate) fn status(&self) -> u16 {
    self.response.status().as_u16()
  }

  /// The value of header `name`, if it is there and is text.
  pub(crate) fn header(&self, name: &HeaderName) -> Option<&str> {
    self.response.headers().get(name).and_then(|value| value.to_str().ok())
  }

  /// The failure the reply's status stands for, with the pause the host asks for; `None` for a success (`2xx`).
  pub(crate) fn refusal(&self, url: &str) -> Option<Failure> {
    Failure::status(url, self.status(), self.header(&RETRY_AFTER))
  }

  /// The next piece of the body, `None` at its end.
  ///
  /// # Errors
  ///
  /// A transient [`Failure`] if the host sends nothing for `stall` or the body breaks off; a permanent one once
  /// `cancel` fires.
  pub(crate) async fn chunk(&mut self, url: &str, stall: Duration, cancel: &Cancel) -> Result<Option<Bytes>, Failure> {
    tokio::select! {
      biased;
      () = cancel.cancelled() => Err(Failure::permanent(IngestError::Cancelled)),
      read = tokio::time::timeout(stall, self.response.chunk()) => match read {
        Ok(Ok(chunk)) => Ok(chunk),
        Ok(Err(error)) => Err(Failure::request(url, &error)),
        Err(_) => Err(silent(url, stall)),
      },
    }
  }
}

/// The transient failure of a host that sent nothing for `stall`.
pub(crate) fn silent(url: &str, stall: Duration) -> Failure {
  Failure::transient(fetch_error(
    url,
    &format!("the host sent nothing for {} ms", stall.as_millis()),
  ))
}

/// The start and the total of a `Content-Range: bytes <start>-<end>/<total>` value, if it parses (`*` is no total).
pub(crate) fn content_range(value: &str) -> Option<(u64, Option<u64>)> {
  let (span, total) = value.trim().strip_prefix("bytes ")?.split_once('/')?;
  let start = span.split_once('-')?.0.trim().parse().ok()?;

  Some((start, total.trim().parse().ok()))
}

/// The HTTP pool of the process: ring rustls with the Mozilla roots, `h2` offered before `http/1.1`, connections
/// kept per host. `resolver`, if given, replaces the system's name lookup (a test counts lookups with it).
///
/// # Errors
///
/// Why the TLS configuration or the pool could not be built, as text.
pub(crate) fn build(resolver: Option<Arc<dyn reqwest::dns::Resolve>>) -> Result<reqwest::Client, String> {
  let mut roots = rustls::RootCertStore::empty();
  roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());

  let mut tls = rustls::ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
    .with_safe_default_protocol_versions()
    .map_err(|error| error.to_string())?
    .with_root_certificates(roots)
    .with_no_client_auth();

  // A configuration handed over ready made is used as it is: without these, HTTP/2 is never offered.
  tls.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];

  let mut builder = reqwest::Client::builder()
    .tls_backend_preconfigured(tls)
    .pool_max_idle_per_host(IDLE_PER_HOST)
    .connect_timeout(CONNECT_TIMEOUT)
    .user_agent(USER_AGENT);

  if let Some(resolver) = resolver {
    builder = builder.dns_resolver(resolver);
  }

  builder.build().map_err(|error| describe(&error))
}

// reqwest's own message names the URL, query string included; this one is made of the kind of failure and the
// errors under it, which name no URL.
/// What went wrong with a request, in words that never name its URL.
pub(crate) fn describe(error: &reqwest::Error) -> String {
  let kind = if let Some(status) = error.status() {
    return format!("http status: {}", status.as_u16());
  } else if error.is_timeout() {
    "timed out"
  } else if error.is_connect() {
    "could not connect"
  } else if error.is_redirect() {
    "a redirect could not be followed"
  } else if error.is_body() || error.is_decode() {
    "the body broke off"
  } else if error.is_builder() {
    "the request is malformed"
  } else {
    "the request failed"
  };

  let mut text = kind.to_owned();
  let mut source = std::error::Error::source(error);

  while let Some(cause) = source {
    text.push_str(": ");
    text.push_str(&cause.to_string());
    source = cause.source();
  }

  text
}

/// A task of the runtime, aborted when this is dropped.
struct Aborting<T>(JoinHandle<T>);

impl<T> Drop for Aborting<T> {
  fn drop(&mut self) {
    self.0.abort();
  }
}

/// Runs `work` on the runtime under a child of `cancel`, and returns its value, or [`IngestError::Cancelled`] at once
/// when `cancel` fires.
///
/// Dropping the returned future fires the child and aborts the task. `at` names the work in the error of a runtime
/// that cannot start or a task that panicked.
///
/// # Errors
///
/// What `work` returns; [`IngestError::Cancelled`] once `cancel` fires; [`from_io`]'s mapping of a runtime that
/// cannot start or a panic.
pub(crate) async fn spawned<T, Fut>(
  cancel: &Cancel,
  at: PathBuf,
  work: impl FnOnce(Cancel) -> Fut,
) -> Result<T, IngestError>
where
  Fut: Future<Output = Result<T, IngestError>> + Send + 'static,
  T: Send + 'static,
{
  if cancel.is_cancelled() {
    return Err(IngestError::Cancelled);
  }

  let runtime = the_io::try_runtime().map_err(|error| from_io(error, &at))?;
  let child = cancel.child();
  let guard = child.guard();
  let mut task = Aborting(runtime.spawn(work(child)));

  let outcome = tokio::select! {
    biased;
    () = cancel.cancelled() => Err(IngestError::Cancelled),
    joined = &mut task.0 => match joined {
      Ok(outcome) => outcome,
      Err(error) if error.is_panic() => Err(from_io(
        IoError::Panicked { what: "a download task panicked".to_owned() },
        &at,
      )),
      Err(_) => Err(IngestError::Cancelled),
    },
  };

  drop(guard);

  outcome
}
