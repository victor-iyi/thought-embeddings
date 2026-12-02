//! A plain client of the dashboard: one request per connection, its one reply read by its length, and an event stream
//! read to its last line.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::time::{Duration, Instant};

use crate::error::{BenchError, check};

/// How long a client waits for the server before it gives up.
const PATIENCE: Duration = Duration::from_secs(60);

/// What the server answered.
#[derive(Debug)]
pub(crate) struct Reply {
  /// The status code.
  pub(crate) status: u16,
  /// The body.
  pub(crate) body: Vec<u8>,
}

/// The error of a socket, as a benchmark's.
pub(crate) fn io(address: &str) -> impl FnOnce(std::io::Error) -> BenchError {
  let path = address.into();

  move |source| BenchError::Io { path, source }
}

/// `text` as a query parameter's value: every byte but an unreserved one percent-encoded.
pub(crate) fn encode(text: &str) -> String {
  text
    .bytes()
    .map(|byte| match byte {
      b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => char::from(byte).to_string(),
      _ => format!("%{byte:02X}"),
    })
    .collect()
}

/// The request `GET path` as the page sends it.
pub(crate) fn request(address: &str, path: &str) -> String {
  format!("GET {path} HTTP/1.1\r\nHost: {address}\r\n\r\n")
}

/// Sends `GET path` and reads one answer: its head, then as many bytes as its `Content-Length` says, and to the
/// close only when it states none. The server keeps a connection alive, so reading to the close would wait for it to
/// close an idle one.
///
/// # Errors
///
/// [`BenchError::Io`] on a socket error and [`BenchError::Check`] if the answer is not HTTP.
pub(crate) fn get(address: &str, path: &str) -> Result<Reply, BenchError> {
  let mut stream = TcpStream::connect(address).map_err(io(address))?;

  stream.set_read_timeout(Some(PATIENCE)).map_err(io(address))?;
  stream
    .write_all(request(address, path).as_bytes())
    .map_err(io(address))?;

  read_reply(&mut stream, address)
}

/// Reads one answer from `stream`: its head, then as many bytes as its `Content-Length` says, and to the close only
/// when it states none.
///
/// # Errors
///
/// As [`get`].
fn read_reply(stream: &mut TcpStream, address: &str) -> Result<Reply, BenchError> {
  let mut bytes = Vec::new();
  let mut chunk = [0_u8; 16 << 10];

  let end = loop {
    if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
      break end + 4;
    }

    let read = stream.read(&mut chunk).map_err(io(address))?;

    check(read > 0, "the answer has an end of head")?;
    bytes.extend_from_slice(&chunk[..read]);
  };

  match content_length(&bytes[..end]) {
    Some(length) => {
      while bytes.len() < end + length {
        let read = stream.read(&mut chunk).map_err(io(address))?;

        check(read > 0, "the answer holds the length it states")?;
        bytes.extend_from_slice(&chunk[..read]);
      }

      bytes.truncate(end + length);
    }
    None => {
      stream.read_to_end(&mut bytes).map_err(io(address))?;
    }
  }

  reply(&bytes)
}

/// Sends `POST path` with `body` as the served page does, from the server's own origin with its control `token`, and
/// reads one answer as [`get`] does.
///
/// # Errors
///
/// As [`get`].
pub(crate) fn post(address: &str, path: &str, body: &str, token: &str) -> Result<Reply, BenchError> {
  let mut stream = TcpStream::connect(address).map_err(io(address))?;

  stream.set_read_timeout(Some(PATIENCE)).map_err(io(address))?;
  stream
    .write_all(
      format!(
        "POST {path} HTTP/1.1\r\nHost: {address}\r\nOrigin: http://{address}\r\nX-The-Control: {token}\r\n\
         Content-Length: {}\r\n\r\n{body}",
        body.len()
      )
      .as_bytes(),
    )
    .map_err(io(address))?;

  read_reply(&mut stream, address)
}

/// The `Content-Length` a head states, if it states one.
fn content_length(head: &[u8]) -> Option<usize> {
  std::str::from_utf8(head)
    .ok()?
    .lines()
    .filter_map(|line| line.split_once(':'))
    .find(|(name, _)| name.trim().eq_ignore_ascii_case("content-length"))
    .and_then(|(_, value)| value.trim().parse().ok())
}

/// The status and body of an HTTP answer.
fn reply(bytes: &[u8]) -> Result<Reply, BenchError> {
  let end = bytes
    .windows(4)
    .position(|window| window == b"\r\n\r\n")
    .ok_or_else(|| BenchError::Check("the answer has an end of head".to_owned()))?;

  let status = std::str::from_utf8(&bytes[..end])
    .ok()
    .and_then(|head| head.lines().next())
    .and_then(|line| line.split(' ').nth(1))
    .and_then(|status| status.parse().ok())
    .ok_or_else(|| BenchError::Check("the answer has a status".to_owned()))?;

  Ok(Reply {
    status,
    body: bytes[end + 4..].to_vec(),
  })
}

/// An event stream, read to the line a test names.
pub(crate) struct Stream {
  /// The connection.
  reader: BufReader<TcpStream>,
}

impl Stream {
  /// Opens `GET /api/stream?runs=<run>` and reads past the head.
  ///
  /// # Errors
  ///
  /// [`BenchError::Io`] on a socket error and [`BenchError::Check`] if the server refuses the stream.
  pub(crate) fn open(address: &str, run: &str, after: Option<u64>) -> Result<Self, BenchError> {
    let mut stream = TcpStream::connect(address).map_err(io(address))?;

    stream.set_read_timeout(Some(PATIENCE)).map_err(io(address))?;

    let path = match after {
      Some(seq) => format!("/api/stream?runs={run}&after={run}:{seq}"),
      None => format!("/api/stream?runs={run}"),
    };

    stream
      .write_all(request(address, &path).as_bytes())
      .map_err(io(address))?;

    let mut reader = BufReader::new(stream);
    let mut status = String::new();

    reader.read_line(&mut status).map_err(io(address))?;
    check(status.contains(" 200 "), "the server accepts the stream")?;

    loop {
      let mut line = String::new();

      reader.read_line(&mut line).map_err(io(address))?;

      if line == "\r\n" || line.is_empty() {
        break;
      }
    }

    Ok(Self { reader })
  }

  /// Reads until a line whose `id:` names a sequence number of at least `last`; returns the lines of events it read.
  ///
  /// # Errors
  ///
  /// [`BenchError::Io`] on a socket error and [`BenchError::Check`] if the stream ends or stalls first.
  pub(crate) fn until(&mut self, last: u64) -> Result<u64, BenchError> {
    let deadline = Instant::now() + PATIENCE;
    let mut events = 0;
    let mut text = String::new();

    loop {
      check(Instant::now() < deadline, "the stream reaches the last line in time")?;

      text.clear();

      let read = self.reader.read_line(&mut text).map_err(io("the event stream"))?;

      check(read > 0, "the stream stays open until the last line")?;

      if text.starts_with("event: line") {
        events += 1;
      }

      if seq_of(&text).is_some_and(|seq| seq >= last) {
        return Ok(events);
      }
    }
  }

  /// [`until`](Self::until), returning the `seq` each `id:` line named, in the order they came: only a line event
  /// carries an id.
  ///
  /// # Errors
  ///
  /// As [`until`](Self::until).
  pub(crate) fn seqs_until(&mut self, last: u64) -> Result<Vec<u64>, BenchError> {
    let deadline = Instant::now() + PATIENCE;
    let mut seqs = Vec::new();
    let mut text = String::new();

    loop {
      check(Instant::now() < deadline, "the stream reaches the last line in time")?;

      text.clear();

      let read = self.reader.read_line(&mut text).map_err(io("the event stream"))?;

      check(read > 0, "the stream stays open until the last line")?;

      if let Some(seq) = seq_of(&text) {
        seqs.push(seq);

        if seq >= last {
          return Ok(seqs);
        }
      }
    }
  }
}

/// The sequence number an `id: <run>:<seq>` line names, if `line` is one.
fn seq_of(line: &str) -> Option<u64> {
  line
    .trim_end_matches(['\r', '\n'])
    .strip_prefix("id: ")?
    .rsplit(':')
    .next()?
    .parse()
    .ok()
}
