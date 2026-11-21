//! The one handler axum calls for every method and path: it rebuilds the server's own [`Request`] from hyper's
//! parts, runs the checks, routes it, runs a cheap read on the store's call lane or a heavy one on the global rayon
//! pool, and turns the [`Response`] into axum's, its body holding the connection's mark of an answer in flight.

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::{ConnectInfo, State};
use axum::http::{HeaderName, HeaderValue, StatusCode};
use the_io::IoError;
use the_store::Cancel;
use the_store::io::{LONG_CALLS, Lane};

use super::gate::{Answering, Conn};
use super::request::{BODY_LIMIT, ParseError, Request, from_parts};
use super::response::{PROTECTIVE, Response};
use super::{Shared, TOKEN_PARAM};

/// An answer: its head and body as a [`Response`], or a head and a body shared rather than copied.
#[derive(Debug)]
pub(super) struct Reply {
  /// The status and headers, and the body when `shared` is `None`.
  pub(super) response: Response,
  /// The body, shared: an embedded file's bytes.
  pub(super) shared: Option<Bytes>,
  /// The body, streamed: an event stream's.
  pub(super) streamed: Option<crate::stream::Streamed>,
}

impl Reply {
  /// An answer whose body is `body`, shared, and whose head is `head`.
  pub(super) fn shared(head: Response, body: Bytes) -> Self {
    Self {
      response: head,
      shared: Some(body),
      streamed: None,
    }
  }

  /// An answer whose head is `head` and whose body, when there is one, is streamed.
  pub(super) fn streamed(head: Response, body: Option<crate::stream::Streamed>) -> Self {
    Self {
      response: head,
      shared: None,
      streamed: body,
    }
  }
}

impl From<Response> for Reply {
  fn from(response: Response) -> Self {
    Self {
      response,
      shared: None,
      streamed: None,
    }
  }
}

/// Every request: rebuilt, checked, routed and answered.
pub(super) async fn handle(
  State(shared): State<Arc<Shared>>,
  ConnectInfo(conn): ConnectInfo<Conn>,
  request: axum::extract::Request,
) -> axum::response::Response {
  let answering = conn.answering();
  let reply = answer(&shared, request).await;

  into_axum(reply, answering)
}

/// The reply to `request`.
async fn answer(shared: &Arc<Shared>, request: axum::extract::Request) -> Reply {
  let request = match rebuild(request).await {
    Ok(request) => request,
    Err(error) => return Reply::from(Response::error(error.status(), &error.to_string())),
  };

  let set_cookie = match shared.guard.admit(&request) {
    Ok(set_cookie) => set_cookie,
    Err(refusal) => return Reply::from(refusal),
  };

  let mut reply = super::router::route(shared, request).await;

  if set_cookie && let Some(token) = shared.guard.url_token() {
    reply.response = reply.response.with(
      "Set-Cookie",
      format!("{TOKEN_PARAM}={token}; Path=/; HttpOnly; SameSite=Strict"),
    );
  }

  reply
}

/// The server's own request from hyper's parts and body, through the same rules as a head read by the parser.
///
/// # Errors
///
/// The [`ParseError`] the parts break, and [`ParseError::Incomplete`] when the body does not arrive.
async fn rebuild(request: axum::extract::Request) -> Result<Request, ParseError> {
  let (parts, body) = request.into_parts();
  let body = axum::body::to_bytes(body, BODY_LIMIT)
    .await
    .map_err(|_| ParseError::Incomplete)?;
  let target = parts.uri.path_and_query().map_or("/", |target| target.as_str());

  // The gate read this head with the server's parser, which takes only UTF-8, so no value loses a byte here.
  let headers = parts
    .headers
    .iter()
    .map(|(name, value)| {
      (
        name.as_str().to_owned(),
        String::from_utf8_lossy(value.as_bytes()).into_owned(),
      )
    })
    .collect();

  from_parts(parts.method.as_str(), target, headers, body.to_vec())
}

/// The read of `GET /api/...` that `request` asks for, as work a pool runs.
pub(super) fn api_read(
  shared: Arc<Shared>,
  request: Arc<Request>,
) -> impl FnOnce(&Cancel) -> Response + Send + 'static {
  move |_| {
    let path = request.path();

    crate::api::get(&shared, &path[1..], &request)
  }
}

/// A cheap read: on the store's call lane.
pub(super) async fn cheap(shared: &Arc<Shared>, request: Request) -> Response {
  let read = api_read(Arc::clone(shared), Arc::new(request));

  the_io::blocking(Lane::Call, &shared.cancel, read)
    .await
    .unwrap_or_else(|error| failed(&error))
}

/// A heavy read: under one of the server's heavy permits, on the global rayon pool, so its own fan-out runs there and
/// never on the call lane.
pub(super) async fn heavy(shared: &Arc<Shared>, request: Request) -> Response {
  let request = Arc::new(request);

  run_heavy(shared, || api_read(Arc::clone(shared), Arc::clone(&request))).await
}

/// Runs the heavy read `read` builds under one of the server's heavy permits, held until it returns: on the global
/// rayon pool, or as [`settled`] says when that pool is refused. `read` builds the work afresh for each try.
pub(super) async fn run_heavy<W>(shared: &Shared, read: impl Fn() -> W) -> Response
where
  W: FnOnce(&Cancel) -> Response + Send + 'static,
{
  heavy_then(shared, &shared.cancel, read, |error| failed(&error)).await
}

/// [`run_heavy`] for work of any result: under one of the server's heavy permits, on the global rayon pool, or as
/// [`settled`] says when that pool is refused; `failure` makes the result of a read that did not run to its end.
pub(crate) async fn heavy_then<T, W>(
  shared: &Shared,
  cancel: &Cancel,
  read: impl Fn() -> W,
  failure: impl Fn(IoError) -> T,
) -> T
where
  T: Send + 'static,
  W: FnOnce(&Cancel) -> T + Send + 'static,
{
  let _permit = shared.heavy.acquire().await;
  let computed = the_io::compute(None, cancel, read()).await;

  settled(computed, cancel, read(), failure).await
}

/// The result of heavy work from what [`the_io::compute`] gave. In a forked child the global pool is refused; the
/// same work, `again`, then runs on the call lane under one of the store's long-call permits, so a forked child's
/// heavy reads never take every call-lane thread. `failure` makes the result of work that did not run to its end.
pub(crate) async fn settled<T, W>(
  computed: Result<T, IoError>,
  cancel: &Cancel,
  again: W,
  failure: impl Fn(IoError) -> T,
) -> T
where
  T: Send + 'static,
  W: FnOnce(&Cancel) -> T + Send + 'static,
{
  match computed {
    Ok(done) => done,
    Err(IoError::Forked) => {
      let _long = LONG_CALLS.acquire().await;

      the_io::blocking(Lane::Call, cancel, again)
        .await
        .unwrap_or_else(&failure)
    }
    Err(error) => failure(error),
  }
}

/// The answer to a read that did not run to its end.
pub(crate) fn failed(error: &IoError) -> Response {
  if matches!(error, IoError::Cancelled) {
    return Response::error(503, "the server is stopping");
  }

  tracing::warn!(%error, "a read of the dashboard did not finish");

  Response::error(500, &format!("the read did not finish: {error}"))
}

/// An answer's body with the connection's mark of an answer in flight: hyper drops it once it holds every byte.
struct Answered {
  /// The bytes.
  bytes: Bytes,
  /// The mark.
  _answering: Answering,
}

impl AsRef<[u8]> for Answered {
  fn as_ref(&self) -> &[u8] {
    &self.bytes
  }
}

/// axum's response for `reply`: its status, the protective headers, its own headers, and its body carrying
/// `answering`. hyper writes the length and the connection's header itself; a header no value can carry is left out.
fn into_axum(reply: Reply, answering: Answering) -> axum::response::Response {
  let Reply {
    response,
    shared,
    streamed,
  } = reply;
  let Response { status, headers, body } = response;
  let body = match streamed {
    Some(streamed) => streamed.into_body(answering),
    None => Body::from(Bytes::from_owner(Answered {
      bytes: shared.unwrap_or_else(|| Bytes::from(body)),
      _answering: answering,
    })),
  };

  let mut out = axum::response::Response::new(body);
  *out.status_mut() = StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);

  let named = PROTECTIVE
    .iter()
    .copied()
    .chain(headers.iter().map(|(name, value)| (*name, value.as_str())));

  for (name, value) in named {
    if let (Ok(name), Ok(value)) = (HeaderName::from_bytes(name.as_bytes()), HeaderValue::from_str(value)) {
      out.headers_mut().append(name, value);
    } else {
      tracing::warn!(name, "a reply's header that HTTP cannot carry was left out");
    }
  }

  out
}
