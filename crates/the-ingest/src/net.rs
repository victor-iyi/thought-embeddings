//! The one HTTP client of a process, used only on the async runtime, and the one mapping of the runtime's errors to
//! the engine's.
//!
//! [`Client::shared`] pools connections for every download, listing and Hub call of the process. Each request takes
//! one `Class::NETWORK` permit for its exchange, and every wait (the reply's head, each piece of its body, a pause
//! before a retry) is raced against the caller's cancel, so a cancel ends it at once. [`from_io`] turns a refusal of
//! the runtime into an [`IngestError`].
//!
//! # Examples
//!
//! ```
//! use the_ingest::net::Client;
//! use the_ingest::testing::Server;
//! use the_store::Cancel;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let server = Server::files([("hello.txt", "hi")])?;
//! let url = format!("{}/hello.txt", server.address());
//! let cancel = Cancel::new();
//!
//! let flag = cancel.clone();
//! let body = the_io::block_on(async move { Client::shared().get_bytes(&url, 1024, &flag).await }, &cancel)??;
//!
//! assert_eq!(&body[..], b"hi");
//! # Ok(())
//! # }
//! ```

use std::ffi::OsString;
use std::fmt;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use bytes::{Bytes, BytesMut};
use reqwest::header::{ACCEPT_ENCODING, CONTENT_LENGTH, CONTENT_RANGE, HeaderName, HeaderValue, RANGE};
use serde::de::DeserializeOwned;
use the_adapter::IngestError;
use the_io::{Class, IoError, OnDrop};
use the_store::Cancel;

use crate::fetch::fetch_error;
use crate::fetch::retry::{Failure, Retry};
use crate::fetch::transport::content_range;
pub(crate) use crate::fetch::transport::{Exchange, build, describe, silent};

// Downloads of one host share its connections; more idle ones than downloads at once would only hold sockets open.
/// Idle connections the client keeps per host.
pub(crate) const IDLE_PER_HOST: usize = 8;

/// What a panicked task of a public async call is told as.
///
/// # Examples
///
/// Shown in use by [`fetch_async`](crate::fetch_async) and [`Client`], whose error names it when a task panics.
pub(crate) const TASK_PANICKED: &str = "a download task panicked";

/// The longest wait to connect to a host.
pub(crate) const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

// A host that accepts a connection and then never answers would otherwise hang the fetch for good. The body has no
// overall limit, since a large file legitimately streams for hours; each read of it has one (`Retry::stall`).
/// The longest wait for a reply's headers once a request is sent.
pub(crate) const RESPONSE_TIMEOUT: Duration = Duration::from_secs(60);

/// The `User-Agent` of every request.
pub(crate) const USER_AGENT: &str = concat!("thought-embeddings/", env!("CARGO_PKG_VERSION"));

/// The proxy variables a client reads when it is built, in both cases.
const PROXY_VARIABLES: [&str; 8] = [
  "ALL_PROXY",
  "all_proxy",
  "HTTPS_PROXY",
  "https_proxy",
  "HTTP_PROXY",
  "http_proxy",
  "NO_PROXY",
  "no_proxy",
];

/// The values of [`PROXY_VARIABLES`] a client was built under.
pub(crate) type Proxies = [Option<OsString>; 8];

// A client handed out lives for the process (a caller may hold it), so one is built per proxy settings ever seen,
// never per change: settings that come back get the client built under them again.
/// The clients of this process, each with its process id and the proxy settings it was built under; a forked child
/// (whose runtime is a new one) forgets its parent's.
static SHARED: Mutex<Vec<(u32, Proxies, &'static Client)>> = Mutex::new(Vec::new());

/// The header a [`Client`] adds to every request.
#[derive(Clone)]
enum Header {
  /// None.
  Absent,
  /// This one; its value is marked sensitive, so the client never prints it.
  Valid(HeaderName, HeaderValue),
  /// One whose name or value is not valid HTTP: every request fails, naming the header but not its value.
  Invalid(String),
}

/// The HTTP client: one connection pool for the process, an optional header sent with every request, and the retry
/// policy of its calls.
///
/// Every [`Client`] made from [`Client::shared`] shares its pool. Its [`Debug`](fmt::Debug) form names the header
/// but never prints its value. An `Authorization` header is dropped when a redirect leads to another host.
///
/// # Examples
///
/// ```
/// use the_ingest::net::Client;
///
/// let client = Client::shared().with_header(Some(("authorization".to_owned(), "Bearer secret".to_owned())));
/// assert!(!format!("{client:?}").contains("secret"));
/// ```
#[derive(Clone)]
pub struct Client {
  /// The pool, or why it could not be built (said by every request).
  http: Result<reqwest::Client, Arc<str>>,
  /// Sent with every request.
  header: Header,
  /// How a call retries, and how long it waits for a silent host.
  retry: Retry,
}

impl fmt::Debug for Client {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let header = match &self.header {
      Header::Absent => None,
      Header::Valid(name, _) => Some(name.as_str()),
      Header::Invalid(name) => Some(name.as_str()),
    };

    f.debug_struct("Client")
      .field("ready", &self.http.is_ok())
      .field("header", &header)
      .field("retry", &self.retry)
      .finish()
  }
}

/// The bytes a range request got back: where they start in the file, and the file's size if the host said it.
///
/// A host that ignores the range answers `200` with the whole file: `start` is then 0 and `bytes` its first bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ranged {
  /// The bytes received.
  pub bytes: Bytes,
  /// The offset in the file of `bytes[0]`.
  pub start: u64,
  /// The file's size, from `Content-Range` (or `Content-Length` on a `200`), if the host gave it.
  pub total: Option<u64>,
}

impl Client {
  /// The client of this process for its proxy variables as they are now: built the first time those settings are
  /// seen, and the same client whenever they are seen again.
  ///
  /// `ALL_PROXY`, `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY` are honoured, in either case. Connections are kept
  /// alive per host, and TLS uses the Mozilla roots built in. A process keeps one client per distinct proxy settings
  /// it used, for its whole life: switching between two settings keeps two.
  #[must_use]
  pub fn shared() -> &'static Self {
    Self::shared_under(std::process::id(), PROXY_VARIABLES.map(std::env::var_os))
  }

  /// The client of process `pid` built under the proxy settings `proxies`, built now if there is none yet.
  pub(crate) fn shared_under(pid: u32, proxies: Proxies) -> &'static Self {
    let mut clients = SHARED.lock().unwrap_or_else(PoisonError::into_inner);

    clients.retain(|(owner, ..)| *owner == pid);

    if let Some((.., client)) = clients.iter().find(|(_, built, _)| *built == proxies) {
      return client;
    }

    let client: &'static Self = Box::leak(Box::new(Self {
      http: build(None).map_err(Arc::from),
      header: Header::Absent,
      retry: Retry::DEFAULT,
    }));
    clients.push((pid, proxies, client));

    client
  }

  /// How many clients this process keeps for the proxy settings `proxies`.
  #[cfg(test)]
  pub(crate) fn kept_under(proxies: &Proxies) -> usize {
    let clients = SHARED.lock().unwrap_or_else(PoisonError::into_inner);

    clients.iter().filter(|(_, built, _)| built == proxies).count()
  }

  /// This client, sending `header` (a name and its value, an access token say) with every request; same pool.
  ///
  /// `None` sends no header. A name or value that is not valid HTTP makes every request fail, naming the header.
  #[must_use]
  pub fn with_header(&self, header: Option<(String, String)>) -> Self {
    let header = match header {
      None => Header::Absent,
      Some((name, value)) => match (HeaderName::try_from(name.as_str()), HeaderValue::try_from(value)) {
        (Ok(name), Ok(mut value)) => {
          value.set_sensitive(true);

          Header::Valid(name, value)
        }
        _ => Header::Invalid(name),
      },
    };

    Self { header, ..self.clone() }
  }

  /// This client, retrying as `retry` says; same pool.
  pub(crate) fn with_retry(&self, retry: Retry) -> Self {
    Self { retry, ..self.clone() }
  }

  /// How this client retries.
  pub(crate) const fn retry(&self) -> &Retry {
    &self.retry
  }

  /// The body at `url`, at most `cap` bytes.
  ///
  /// A failure that may pass (a dropped connection, a `503`) is retried, after a pause that `cancel` ends.
  ///
  /// # Errors
  ///
  /// [`IngestError::Fetch`] if the host refuses, the request fails for good, or the body is larger than `cap`;
  /// [`IngestError::Cancelled`] once `cancel` fires.
  pub async fn get_bytes(&self, url: &str, cap: u64, cancel: &Cancel) -> Result<Bytes, IngestError> {
    Ok(self.read(url, None, cap, cancel).await?.bytes)
  }

  /// The bytes of `range` of the file at `url`, at most `cap` of them.
  ///
  /// A host that ignores the range and answers `200` sends the whole file: its first `cap` bytes are kept, with
  /// `start` 0, and the rest is not read.
  ///
  /// # Errors
  ///
  /// As [`Client::get_bytes`]; a `206` reply larger than `cap` is refused.
  pub async fn get_range(
    &self,
    url: &str,
    range: Range<u64>,
    cap: u64,
    cancel: &Cancel,
  ) -> Result<Ranged, IngestError> {
    if range.is_empty() {
      return Ok(Ranged {
        bytes: Bytes::new(),
        start: range.start,
        total: None,
      });
    }

    self.read(url, Some(range), cap, cancel).await
  }

  /// The JSON document at `url`, at most `cap` bytes, read as a `T`.
  ///
  /// # Errors
  ///
  /// As [`Client::get_bytes`]; [`IngestError::Fetch`] if the body is not a `T`.
  pub async fn get_json<T: DeserializeOwned>(&self, url: &str, cap: u64, cancel: &Cancel) -> Result<T, IngestError> {
    let body = self.get_bytes(url, cap, cancel).await?;

    serde_json::from_slice(&body).map_err(|error| fetch_error(url, &error))
  }

  /// One call, retried as the policy says, run on the runtime under a child of `cancel`.
  async fn read(&self, url: &str, range: Option<Range<u64>>, cap: u64, cancel: &Cancel) -> Result<Ranged, IngestError> {
    let (client, owned) = (self.clone(), url.to_owned());

    // Each attempt borrows the task's own client, URL and cancel; only the range, which is plain data, is copied.
    let work = move |child: Cancel| async move {
      client
        .retry
        .run(&child, without_query(&owned), |_| {
          client.read_once(&owned, range.clone(), cap, &child)
        })
        .await
    };

    // The path an error names is built only when there is an error.
    the_io::spawned(
      cancel,
      OnDrop::Abort,
      TASK_PANICKED,
      |error| from_io(error, Path::new(without_query(url))),
      work,
    )
    .await
  }

  /// One exchange of a call: the reply checked, its body read up to `cap`.
  async fn read_once(
    &self,
    url: &str,
    range: Option<Range<u64>>,
    cap: u64,
    cancel: &Cancel,
  ) -> Result<Ranged, Failure> {
    let mut asked = Vec::new();

    if let Some(range) = &range {
      asked.push((ACCEPT_ENCODING, "identity".to_owned()));
      asked.push((RANGE, format!("bytes={}-{}", range.start, range.end - 1)));
    }

    let mut exchange = self.send(url, &asked, cancel).await?;

    if let Some(refused) = exchange.refusal(url) {
      return Err(refused);
    }

    let partial = exchange.status() == 206;

    let (start, total) = if partial {
      let range = exchange.header(&CONTENT_RANGE).and_then(content_range);

      (range.map_or(0, |(start, _)| start), range.and_then(|(_, total)| total))
    } else {
      (
        0,
        exchange
          .header(&CONTENT_LENGTH)
          .and_then(|length| length.trim().parse().ok()),
      )
    };

    // A host that ignored the range sends the whole file: its start is kept, the rest is never read.
    let keeps_prefix = range.is_some() && !partial;

    if !keeps_prefix && exchange.response.content_length().is_some_and(|length| length > cap) {
      return Err(Failure::permanent(fetch_error(
        url,
        &format!("the reply is larger than {cap} bytes"),
      )));
    }

    let mut body = BytesMut::new();
    let limit = usize::try_from(cap).unwrap_or(usize::MAX);

    while let Some(chunk) = exchange.chunk(url, self.retry.stall, cancel).await? {
      let room = limit - body.len();

      if chunk.len() > room {
        if keeps_prefix {
          body.extend_from_slice(&chunk[..room]);

          break;
        }

        return Err(Failure::permanent(fetch_error(
          url,
          &format!("the reply is larger than {cap} bytes"),
        )));
      }

      body.extend_from_slice(&chunk);

      if keeps_prefix && body.len() == limit {
        break;
      }
    }

    Ok(Ranged {
      bytes: body.freeze(),
      start,
      total,
    })
  }

  /// Sends a `GET` of `url` with `asked` and this client's header, once a `Class::NETWORK` permit is free.
  ///
  /// The permit is held by the [`Exchange`] until it is dropped, so it covers one exchange and never a pause.
  ///
  /// # Errors
  ///
  /// A [`Failure`]: transient or permanent as [`Failure::request`] decides, transient if no head comes within
  /// [`RESPONSE_TIMEOUT`], permanent if the client could not be built, the header is not valid HTTP or `cancel`
  /// fires.
  pub(crate) async fn send(
    &self,
    url: &str,
    asked: &[(HeaderName, String)],
    cancel: &Cancel,
  ) -> Result<Exchange, Failure> {
    let http = self
      .http
      .as_ref()
      .map_err(|why| Failure::permanent(fetch_error(url, &format!("the HTTP client could not start: {why}"))))?;

    let permit = tokio::select! {
      biased;
      () = cancel.cancelled() => return Err(Failure::permanent(IngestError::Cancelled)),
      permit = Class::NETWORK.permits().acquire() => permit,
    };

    let mut request = http.get(url);

    for (name, value) in asked {
      request = request.header(name.clone(), value.as_str());
    }

    match &self.header {
      Header::Absent => {}
      Header::Valid(name, value) => request = request.header(name.clone(), value.clone()),
      Header::Invalid(name) => {
        return Err(Failure::permanent(fetch_error(
          url,
          &format!("the header {name:?} is not a valid HTTP header"),
        )));
      }
    }

    let sent = tokio::select! {
      biased;
      () = cancel.cancelled() => return Err(Failure::permanent(IngestError::Cancelled)),
      sent = tokio::time::timeout(RESPONSE_TIMEOUT, request.send()) => sent,
    };

    match sent {
      Ok(Ok(response)) => Ok(Exchange::new(response, permit)),
      Ok(Err(error)) => Err(Failure::request(url, &error)),
      Err(_) => Err(Failure::transient(fetch_error(
        url,
        &format!("no reply within {} s", RESPONSE_TIMEOUT.as_secs()),
      ))),
    }
  }
}

/// `url` without its query string, which may carry a signature: what a message may name.
pub(crate) fn without_query(url: &str) -> &str {
  url.split_once('?').map_or(url, |(path, _)| path)
}

/// A client on the pool `http`, with no header and the default retry policy.
#[cfg(test)]
pub(crate) fn client_on(http: reqwest::Client) -> Client {
  Client {
    http: Ok(http),
    header: Header::Absent,
    retry: Retry::DEFAULT,
  }
}

/// Maps a refusal or failure of the async runtime to the engine's error; `path` names the work in an I/O error.
///
/// A cancel and a closed task are [`IngestError::Cancelled`]; a call refused on a runtime or rayon thread is
/// [`IngestError::WrongThread`], naming the call to use there; a panic, a runtime that cannot start and a forked
/// process are [`IngestError::Io`] at `path`.
///
/// # Examples
///
/// ```
/// use the_ingest::IngestError;
/// use the_ingest::net::from_io;
/// use the_io::IoError;
///
/// let refused = from_io(IoError::SyncOnWorker { use_instead: "the_ingest::fetch_async" }, "data".as_ref());
/// assert!(matches!(refused, IngestError::WrongThread { use_instead: "the_ingest::fetch_async" }));
/// assert!(from_io(IoError::Cancelled, "data".as_ref()).is_cancelled());
/// ```
#[must_use]
pub fn from_io(error: IoError, path: &Path) -> IngestError {
  match error {
    IoError::Cancelled | IoError::Closed => IngestError::Cancelled,
    IoError::SyncInsideRuntime { use_instead } | IoError::SyncOnWorker { use_instead } => {
      IngestError::WrongThread { use_instead }
    }
    error @ (IoError::Panicked { .. } | IoError::Runtime(_) | IoError::Forked) => {
      IngestError::io(path, std::io::Error::other(error))
    }
  }
}
