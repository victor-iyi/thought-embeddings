//! The request parser: one HTTP/1.1 request head, read under a byte limit, with its target split into decoded path
//! segments and query pairs. It never panics, whatever the bytes; a property test holds it to that.

use std::io::Read;
use std::net::TcpStream;
use std::time::Instant;

/// The most bytes a request head may take, blank line included.
pub const HEAD_LIMIT: usize = 8 << 10;

/// The most headers one request may carry.
pub const HEADER_COUNT: usize = 64;

/// The most bytes a request body may take: the one `POST` carries a few words of JSON.
pub const BODY_LIMIT: usize = 4 << 10;

/// The request methods the server tells apart.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Method {
  /// `GET`.
  Get,
  /// `HEAD`: answered as `GET` without its body.
  Head,
  /// `POST`.
  Post,
  /// `OPTIONS`: always refused, so no preflight is ever answered.
  Options,
  /// Any other token.
  Other(String),
}

/// One request: its method, its decoded path segments and query, its headers and its body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
  /// The method.
  pub method: Method,
  /// The path's segments, each percent-decoded on its own, so an encoded `/` stays inside its segment.
  pub segments: Vec<String>,
  /// The query's pairs, percent-decoded, `+` read as a space, in order.
  pub query: Vec<(String, String)>,
  /// The headers in order, names lower-cased, values trimmed.
  pub headers: Vec<(String, String)>,
  /// The body, at most [`BODY_LIMIT`] bytes.
  pub body: Vec<u8>,
}

impl Request {
  /// The first value of header `name` (lower case).
  #[must_use]
  pub fn header(&self, name: &str) -> Option<&str> {
    self
      .headers
      .iter()
      .find(|(key, _)| key == name)
      .map(|(_, value)| value.as_str())
  }

  /// The first value of query parameter `name`.
  #[must_use]
  pub fn param(&self, name: &str) -> Option<&str> {
    self
      .query
      .iter()
      .find(|(key, _)| key == name)
      .map(|(_, value)| value.as_str())
  }

  /// The path's segments as string slices.
  #[must_use]
  pub fn path(&self) -> Vec<&str> {
    self.segments.iter().map(String::as_str).collect()
  }
}

/// Why a request was refused before it was routed.
///
/// # Examples
///
/// ```
/// use the_dash::http::request::ParseError;
///
/// assert_eq!(ParseError::BodyTooLarge.to_string(), "the request body passes the limit of 4096 bytes");
/// assert_eq!(ParseError::BodyTooLarge.status(), 413);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ParseError {
  /// The head ended before its blank line.
  #[error("the request ended before its headers did")]
  Incomplete,
  /// The head passed [`HEAD_LIMIT`] bytes or [`HEADER_COUNT`] headers.
  #[error("the request's headers pass the limit of {HEAD_LIMIT} bytes or {HEADER_COUNT} headers")]
  TooLarge,
  /// The body passed [`BODY_LIMIT`] bytes.
  #[error("the request body passes the limit of {BODY_LIMIT} bytes")]
  BodyTooLarge,
  /// The head is not a well-formed HTTP/1.x request.
  #[error("the request is malformed: {0}")]
  Malformed(&'static str),
}

impl ParseError {
  /// The status this refusal is answered with.
  #[must_use]
  pub fn status(&self) -> u16 {
    match self {
      Self::Incomplete | Self::Malformed(_) => 400,
      Self::TooLarge => 431,
      Self::BodyTooLarge => 413,
    }
  }
}

/// Where the head ends in `bytes`: the index after its blank line.
pub(crate) fn head_end(bytes: &[u8]) -> Option<usize> {
  bytes
    .windows(4)
    .position(|window| window == b"\r\n\r\n")
    .map(|at| at + 4)
}

/// Reads one request from `reader`: the head under [`HEAD_LIMIT`], then a body of its `Content-Length` under
/// [`BODY_LIMIT`].
///
/// # Errors
///
/// A [`ParseError`] for a request that is cut short, too large or malformed; an I/O failure (a read timeout among
/// them) reads as [`ParseError::Incomplete`].
pub fn read_request(reader: &mut impl Read) -> Result<Request, ParseError> {
  read_request_within(reader, HEAD_LIMIT)
}

/// [`read_request`] with the head under `head_limit` bytes instead of [`HEAD_LIMIT`].
///
/// # Errors
///
/// As [`read_request`].
pub fn read_request_within(reader: &mut impl Read, head_limit: usize) -> Result<Request, ParseError> {
  let mut buffer = vec![0_u8; head_limit];
  let mut filled = 0;

  let end = loop {
    if let Some(end) = head_end(&buffer[..filled]) {
      break end;
    }

    if filled == buffer.len() {
      return Err(ParseError::TooLarge);
    }

    match reader.read(&mut buffer[filled..]) {
      Ok(0) | Err(_) => return Err(ParseError::Incomplete),
      Ok(read) => filled += read,
    }
  };

  let mut request = parse_head_within(&buffer[..end], head_limit)?;
  let length = content_length(&request)?;

  // What the head read took of the body already, then the rest.
  let mut body = buffer[end..filled].to_vec();
  body.truncate(length);

  if body.len() < length {
    let mut rest = vec![0_u8; length - body.len()];
    reader.read_exact(&mut rest).map_err(|_| ParseError::Incomplete)?;
    body.extend_from_slice(&rest);
  }

  request.body = body;

  Ok(request)
}

/// [`read_request_within`] from a socket that must send its whole request, body included, before `deadline`.
///
/// # Errors
///
/// As [`read_request`]; a request still unread at `deadline` is [`ParseError::Incomplete`].
pub fn read_request_until(stream: &mut TcpStream, head_limit: usize, deadline: Instant) -> Result<Request, ParseError> {
  read_request_within(&mut Deadline { stream, deadline }, head_limit)
}

/// A socket whose reads all end by one instant: each read waits only for the time left.
struct Deadline<'a> {
  /// The socket.
  stream: &'a mut TcpStream,
  /// When reading ends.
  deadline: Instant,
}

impl Read for Deadline<'_> {
  fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
    let left = self.deadline.saturating_duration_since(Instant::now());

    // A zero timeout is refused by the socket, so no time left ends the read here.
    if left.is_zero() {
      return Err(std::io::ErrorKind::TimedOut.into());
    }

    self.stream.set_read_timeout(Some(left))?;

    self.stream.read(buffer)
  }
}

/// The body length the head states, refused past [`BODY_LIMIT`]; a chunked body is refused.
///
/// # Errors
///
/// [`ParseError::Malformed`] for a length that is not a number or a chunked body, [`ParseError::BodyTooLarge`] past
/// the limit.
pub(crate) fn content_length(request: &Request) -> Result<usize, ParseError> {
  if request.header("transfer-encoding").is_some() {
    return Err(ParseError::Malformed("a transfer encoding is not accepted"));
  }

  let Some(length) = request.header("content-length") else {
    return Ok(0);
  };
  let length: usize = length
    .parse()
    .map_err(|_| ParseError::Malformed("a content length that is not a number"))?;

  if length > BODY_LIMIT {
    return Err(ParseError::BodyTooLarge);
  }

  Ok(length)
}

/// Parses a request head: the request line and the headers, up to and including the blank line. The body is left
/// empty.
///
/// # Errors
///
/// [`ParseError::TooLarge`] past [`HEAD_LIMIT`] bytes or [`HEADER_COUNT`] headers, [`ParseError::Incomplete`] for a
/// head without its blank line, and [`ParseError::Malformed`] for anything else that is not HTTP/1.x.
pub fn parse_head(bytes: &[u8]) -> Result<Request, ParseError> {
  parse_head_within(bytes, HEAD_LIMIT)
}

/// [`parse_head`] with the head under `head_limit` bytes.
///
/// # Errors
///
/// As [`parse_head`].
pub(crate) fn parse_head_within(bytes: &[u8], head_limit: usize) -> Result<Request, ParseError> {
  if bytes.len() > head_limit {
    return Err(ParseError::TooLarge);
  }

  let end = head_end(bytes).ok_or(ParseError::Incomplete)?;
  let text = std::str::from_utf8(&bytes[..end - 4]).map_err(|_| ParseError::Malformed("a head that is not UTF-8"))?;
  let mut lines = text.split("\r\n");

  let line = lines.next().ok_or(ParseError::Malformed("no request line"))?;
  let mut parts = line.split(' ');
  let (Some(method), Some(target), Some(version), None) = (parts.next(), parts.next(), parts.next(), parts.next())
  else {
    return Err(ParseError::Malformed("a request line that is not three words"));
  };

  if version != "HTTP/1.1" && version != "HTTP/1.0" {
    return Err(ParseError::Malformed("a version other than HTTP/1.x"));
  }

  let method = method_of(method)?;
  let (segments, query) = parse_target(target)?;
  let mut headers = Vec::new();

  for line in lines {
    if headers.len() == HEADER_COUNT {
      return Err(ParseError::TooLarge);
    }

    headers.push(parse_header(line)?);
  }

  Ok(Request {
    method,
    segments,
    query,
    headers,
    body: Vec::new(),
  })
}

/// A request rebuilt from parts another parser already split: its method, its target as sent, its headers as
/// name and value, and its body. The target and the headers go through the same rules as [`parse_head`], so the
/// segments, query and headers are the values a head read here would give.
///
/// # Errors
///
/// [`ParseError::Malformed`] as [`parse_head`] gives it, [`ParseError::TooLarge`] past [`HEADER_COUNT`] headers, and
/// [`ParseError::BodyTooLarge`] for a body past [`BODY_LIMIT`].
pub(crate) fn from_parts(
  method: &str,
  target: &str,
  headers: Vec<(String, String)>,
  body: Vec<u8>,
) -> Result<Request, ParseError> {
  if headers.len() > HEADER_COUNT {
    return Err(ParseError::TooLarge);
  }

  if body.len() > BODY_LIMIT {
    return Err(ParseError::BodyTooLarge);
  }

  let method = method_of(method)?;
  let (segments, query) = parse_target(target)?;
  let headers = headers
    .into_iter()
    .map(|(name, value)| header(&name, &value))
    .collect::<Result<Vec<_>, _>>()?;

  Ok(Request {
    method,
    segments,
    query,
    headers,
    body,
  })
}

/// The method a token names.
///
/// # Errors
///
/// [`ParseError::Malformed`] for an empty token or one with characters a method cannot hold.
fn method_of(token: &str) -> Result<Method, ParseError> {
  if token.is_empty() || !token.bytes().all(|byte| byte.is_ascii_uppercase()) {
    return Err(ParseError::Malformed("a method that is not an upper-case token"));
  }

  Ok(match token {
    "GET" => Method::Get,
    "HEAD" => Method::Head,
    "POST" => Method::Post,
    "OPTIONS" => Method::Options,
    other => Method::Other(other.to_owned()),
  })
}

/// One header line as a lower-cased name and a trimmed value.
///
/// # Errors
///
/// [`ParseError::Malformed`] for a line without a colon, a name that is not a token, a folded line, or a value with a
/// control character.
fn parse_header(line: &str) -> Result<(String, String), ParseError> {
  let (name, value) = line
    .split_once(':')
    .ok_or(ParseError::Malformed("a header without a colon"))?;

  header(name, value)
}

/// One header's name and value, lower-cased and trimmed.
///
/// # Errors
///
/// [`ParseError::Malformed`] for a name that is not a token, or a value with a control character.
fn header(name: &str, value: &str) -> Result<(String, String), ParseError> {
  if name.is_empty() || !name.bytes().all(is_token) {
    return Err(ParseError::Malformed("a header name that is not a token"));
  }

  if value.bytes().any(|byte| byte.is_ascii_control() && byte != b'\t') {
    return Err(ParseError::Malformed("a header value with a control character"));
  }

  Ok((name.to_ascii_lowercase(), value.trim().to_owned()))
}

/// Whether `byte` may appear in a header name.
fn is_token(byte: u8) -> bool {
  byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
}

/// A target's decoded path segments and query pairs.
type Target = (Vec<String>, Vec<(String, String)>);

/// The decoded path segments and query pairs of a request target.
///
/// # Errors
///
/// [`ParseError::Malformed`] for a target that is not an absolute path or holds a bad escape.
fn parse_target(target: &str) -> Result<Target, ParseError> {
  if !target.starts_with('/') {
    return Err(ParseError::Malformed("a target that is not an absolute path"));
  }

  // A fragment is never sent by a browser; one that arrives is dropped.
  let target = target.split_once('#').map_or(target, |(before, _)| before);
  let (path, query) = target.split_once('?').unwrap_or((target, ""));

  let segments = path[1..]
    .split('/')
    .filter(|segment| !segment.is_empty())
    .map(|segment| decode(segment, false))
    .collect::<Result<Vec<_>, _>>()?;

  let query = query
    .split('&')
    .filter(|pair| !pair.is_empty())
    .map(|pair| {
      let (key, value) = pair.split_once('=').unwrap_or((pair, ""));

      Ok((decode(key, true)?, decode(value, true)?))
    })
    .collect::<Result<Vec<_>, ParseError>>()?;

  Ok((segments, query))
}

/// Percent-decodes `text`; in a query (`plus`), `+` is a space.
///
/// # Errors
///
/// [`ParseError::Malformed`] for an escape that is not two hex digits, or bytes that are not UTF-8.
pub fn decode(text: &str, plus: bool) -> Result<String, ParseError> {
  let bytes = text.as_bytes();
  let mut out = Vec::with_capacity(bytes.len());
  let mut at = 0;

  while at < bytes.len() {
    match bytes[at] {
      b'%' => {
        let high = bytes.get(at + 1).and_then(|byte| hex(*byte));
        let low = bytes.get(at + 2).and_then(|byte| hex(*byte));
        let (Some(high), Some(low)) = (high, low) else {
          return Err(ParseError::Malformed("a percent escape that is not two hex digits"));
        };

        out.push(high << 4 | low);
        at += 3;
      }
      b'+' if plus => {
        out.push(b' ');
        at += 1;
      }
      byte => {
        out.push(byte);
        at += 1;
      }
    }
  }

  String::from_utf8(out).map_err(|_| ParseError::Malformed("an escape that decodes to bytes that are not UTF-8"))
}

/// The value of one hex digit.
fn hex(byte: u8) -> Option<u8> {
  char::from(byte).to_digit(16).and_then(|digit| u8::try_from(digit).ok())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_request_line_and_its_headers_read_back() -> Result<(), ParseError> {
    let request = parse_head(b"GET /api/runs/a%2Fb/series?names=loss%2Ftotal,lr&px=900 HTTP/1.1\r\nHost: x\r\n\r\n")?;

    assert_eq!(request.method, Method::Get);
    assert_eq!(request.segments, ["api", "runs", "a/b", "series"]);
    assert_eq!(request.param("names"), Some("loss/total,lr"));
    assert_eq!(request.header("host"), Some("x"));

    Ok(())
  }

  #[test]
  fn a_head_past_its_limit_is_too_large() {
    let mut bytes = b"GET / HTTP/1.1\r\nX: ".to_vec();
    bytes.resize(HEAD_LIMIT + 10, b'a');
    bytes.extend_from_slice(b"\r\n\r\n");

    assert_eq!(read_request(&mut bytes.as_slice()), Err(ParseError::TooLarge));
  }

  #[test]
  fn a_lowered_head_limit_is_the_one_held() {
    let bytes = b"GET /a-path-of-some-length HTTP/1.1\r\nHost: localhost\r\n\r\n";

    assert_eq!(
      read_request_within(&mut bytes.as_slice(), 32),
      Err(ParseError::TooLarge)
    );
    assert!(read_request_within(&mut bytes.as_slice(), bytes.len()).is_ok());
  }

  #[test]
  fn a_body_is_read_to_its_length() -> Result<(), ParseError> {
    let bytes = b"POST /x HTTP/1.1\r\nContent-Length: 5\r\n\r\nhelloextra";
    let request = read_request(&mut bytes.as_slice())?;

    assert_eq!(request.body, b"hello");

    Ok(())
  }
}
