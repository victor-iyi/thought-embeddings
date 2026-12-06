//! A response: a status, headers and a body. The server hands it to hyper, which frames it on a kept-alive
//! connection; [`Response::write_to`] writes it whole with `Connection: close`, for a refusal that ends its
//! connection. No response carries an `Access-Control-Allow-*` header; every one carries the same few protective
//! headers.

use std::fmt::Write as _;
use std::io::Write;

use serde::Serialize;

/// The headers every response carries: no sniffing, no framing by another site, no referrer.
pub(crate) const PROTECTIVE: [(&str, &str); 4] = [
  ("X-Content-Type-Options", "nosniff"),
  ("X-Frame-Options", "DENY"),
  ("Content-Security-Policy", "frame-ancestors 'none'"),
  ("Referrer-Policy", "no-referrer"),
];

/// A response, written whole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Response {
  /// The status code.
  pub status: u16,
  /// The headers beyond the ones every response carries.
  pub headers: Vec<(&'static str, String)>,
  /// The body.
  pub body: Vec<u8>,
}

impl Response {
  /// A response of `status` with `body` of `content_type`, not to be cached without asking.
  #[must_use]
  pub fn new(status: u16, content_type: &str, body: Vec<u8>) -> Self {
    Self {
      status,
      headers: vec![
        ("Content-Type", content_type.to_owned()),
        ("Cache-Control", "no-cache".to_owned()),
      ],
      body,
    }
  }

  /// A JSON response of `status` holding `value`.
  #[must_use]
  pub fn json(status: u16, value: &impl Serialize) -> Self {
    match serde_json::to_vec(value) {
      Ok(body) => Self::new(status, "application/json", body),
      Err(error) => Self::error(500, &format!("the reply did not serialise: {error}")),
    }
  }

  /// A JSON error, `{"error": message}`.
  #[must_use]
  pub fn error(status: u16, message: &str) -> Self {
    let body = serde_json::json!({ "error": message, "status": status });

    Self::new(status, "application/json", body.to_string().into_bytes())
  }

  /// Adds a header.
  #[must_use]
  pub fn with(mut self, name: &'static str, value: impl Into<String>) -> Self {
    self.headers.push((name, value.into()));
    self
  }

  /// The value of header `name`, matched without regard to case.
  #[must_use]
  pub fn header(&self, name: &str) -> Option<&str> {
    self
      .headers
      .iter()
      .find(|(key, _)| key.eq_ignore_ascii_case(name))
      .map(|(_, value)| value.as_str())
  }

  /// Writes the response to `out`, without its body for a `HEAD` request.
  ///
  /// # Errors
  ///
  /// The writer's errors.
  pub fn write_to(&self, out: &mut impl Write, with_body: bool) -> std::io::Result<()> {
    let mut head = format!("HTTP/1.1 {} {}\r\n", self.status, reason(self.status));

    for (name, value) in PROTECTIVE {
      let _ = write!(head, "{name}: {value}\r\n");
    }

    for (name, value) in &self.headers {
      let _ = write!(head, "{name}: {value}\r\n");
    }

    let _ = write!(head, "Content-Length: {}\r\nConnection: close\r\n\r\n", self.body.len());
    out.write_all(head.as_bytes())?;

    if with_body {
      out.write_all(&self.body)?;
    }

    out.flush()
  }
}

/// Writes the head of an event stream: no length, the connection closes when the stream ends.
///
/// # Errors
///
/// The writer's errors.
pub fn write_stream_head(out: &mut impl Write) -> std::io::Result<()> {
  let mut head = String::from("HTTP/1.1 200 OK\r\n");

  for (name, value) in PROTECTIVE {
    let _ = write!(head, "{name}: {value}\r\n");
  }

  head.push_str("Content-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
  out.write_all(head.as_bytes())?;

  out.flush()
}

/// The reason phrase of a status.
fn reason(status: u16) -> &'static str {
  match status {
    200 => "OK",
    202 => "Accepted",
    304 => "Not Modified",
    400 => "Bad Request",
    401 => "Unauthorized",
    403 => "Forbidden",
    404 => "Not Found",
    405 => "Method Not Allowed",
    409 => "Conflict",
    413 => "Content Too Large",
    429 => "Too Many Requests",
    431 => "Request Header Fields Too Large",
    500 => "Internal Server Error",
    503 => "Service Unavailable",
    504 => "Gateway Timeout",
    _ => "Status",
  }
}
