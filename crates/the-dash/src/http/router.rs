//! One connection: read its request, run the checks, route it to a page, a file, the API, the event stream or control,
//! and write the answer.

use std::net::{Shutdown, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::request::{Method, Request, read_request_until};
use super::response::Response;
use super::{Open, Shared, TOKEN_PARAM};

/// How long writing a reply may block.
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);

/// Serves one connection; `open` counts it until it closes.
pub(super) fn handle(shared: &Arc<Shared>, mut stream: TcpStream, open: Open) {
  let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));

  // One deadline for the whole request, so a client that sends a byte at a time cannot hold a worker.
  let deadline = Instant::now() + shared.limits.read_timeout;
  let request = match read_request_until(&mut stream, shared.limits.header_bytes, deadline) {
    Ok(request) => request,
    Err(error) => {
      let _ = Response::error(error.status(), &error.to_string()).write_to(&mut stream, true);
      let _ = stream.shutdown(Shutdown::Both);

      return;
    }
  };

  let set_cookie = match shared.guard.admit(&request) {
    Ok(set_cookie) => set_cookie,
    Err(refusal) => {
      let _ = refusal.write_to(&mut stream, true);
      let _ = stream.shutdown(Shutdown::Both);

      return;
    }
  };

  if request.method == Method::Get && request.path() == ["api", "stream"] {
    // The stream holds its own thread for as long as the client listens, and its connection stays counted.
    let shared = Arc::clone(shared);
    let spawned = std::thread::Builder::new()
      .name("the-dash-stream".to_owned())
      .spawn(move || {
        crate::stream::serve_stream(&shared, &request, stream);
        drop(open);
      });

    if let Err(error) = spawned {
      tracing::warn!(%error, "an event stream could not start");
    }

    return;
  }

  let mut response = route(shared, &request);

  if set_cookie && let Some(token) = shared.guard.url_token() {
    response = response.with(
      "Set-Cookie",
      format!("{TOKEN_PARAM}={token}; Path=/; HttpOnly; SameSite=Strict"),
    );
  }

  let _ = response.write_to(&mut stream, request.method != Method::Head);
  let _ = stream.shutdown(Shutdown::Both);
}

/// The answer to a request that passed [`super::checks::Guard::admit`].
fn route(shared: &Shared, request: &Request) -> Response {
  let path = request.path();

  match request.method {
    Method::Get | Method::Head => match path.as_slice() {
      [] => shared.files.answer("index.html", request).unwrap_or_else(not_found),
      ["assets", rest @ ..] => shared.files.answer(&rest.join("/"), request).unwrap_or_else(not_found),
      ["api", ..] => crate::api::get(shared, &path[1..], request),
      _ => not_found(),
    },
    Method::Post => {
      if let Err(refusal) = shared.guard.admit_post(request) {
        return refusal;
      }

      match path.as_slice() {
        ["api", "runs", id, "control"] => crate::control::post(shared, id, &request.body),
        _ => not_found(),
      }
    }
    Method::Options | Method::Other(_) => {
      Response::error(405, "only GET and one POST are served").with("Allow", "GET, HEAD, POST")
    }
  }
}

/// The 404 answer.
pub(crate) fn not_found() -> Response {
  Response::error(404, "no such path")
}
