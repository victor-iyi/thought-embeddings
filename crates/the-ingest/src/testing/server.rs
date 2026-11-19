//! A local HTTP server that answers as a test tells it to, and remembers what it was asked.

use std::fmt::Write as _;
use std::io::{self, BufRead as _, BufReader, Write as _};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, PoisonError};

use sha2::{Digest as _, Sha256};

use crate::fetch::hex;

/// One request a [`Server`] answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Seen {
  /// The request's path (`/S1.csv`).
  pub path: String,
  /// The start of a `Range: bytes=<start>-` header, if the request had one.
  pub range: Option<u64>,
  /// The `Accept-Encoding` asked for, if any. Several such headers are joined by `, `, so none hides another.
  pub encoding: Option<String>,
}

/// What a [`Server`] does before it sends the next piece of a body: sleep, wait for a signal, cancel a fetch.
pub type Wait = Box<dyn FnOnce()>;

/// What a [`Server`] answers a request with.
///
/// The constructors cover the usual answers. Any field can be set on top of one with struct update syntax.
///
/// # Examples
///
/// ```
/// use the_ingest::testing::Reply;
///
/// // "Too many requests", with the pause the host asks for.
/// let busy = Reply {
///   headers: vec![("retry-after", "2".to_owned())],
///   ..Reply::status(429)
/// };
///
/// assert_eq!((busy.status, busy.body.len()), (429, 0));
/// ```
pub struct Reply {
  /// The status code.
  pub status: u16,
  /// Headers beyond `connection` and `content-length`.
  pub headers: Vec<(&'static str, String)>,
  /// The body, sent at once.
  pub body: Vec<u8>,
  /// Whether to declare `content-length` (of `body` and `rest` together).
  ///
  /// Without it the body ends when the connection closes.
  pub declare: bool,
  /// More pieces of the body, each sent once its wait returns: a body that arrives bit by bit.
  pub rest: Vec<(Wait, Vec<u8>)>,
}

impl Reply {
  /// `200` with `body`.
  pub fn ok(body: impl Into<Vec<u8>>) -> Self {
    Self {
      status: 200,
      headers: Vec::new(),
      body: body.into(),
      declare: true,
      rest: Vec::new(),
    }
  }

  /// An empty reply with status `status`.
  #[must_use]
  pub fn status(status: u16) -> Self {
    Self {
      status,
      ..Self::ok(Vec::new())
    }
  }

  /// `206` with `body` from byte `start` on, whose `content-range` claims to start at byte `claimed`.
  ///
  /// An honest host claims what it sends (`claimed == start`); a test of a host that answers another range than it
  /// was asked for passes two different offsets. A `start` past the end of `body` sends nothing.
  #[must_use]
  pub fn part(body: &[u8], start: usize, claimed: usize) -> Self {
    Self {
      status: 206,
      headers: vec![(
        "content-range",
        format!("bytes {claimed}-{}/{}", body.len().saturating_sub(1), body.len()),
      )],
      ..Self::ok(body.get(start..).unwrap_or_default())
    }
  }

  /// `200` with `body` and no declared length, ended by closing the connection: a body cut short.
  #[must_use]
  pub fn cut(body: &[u8]) -> Self {
    Self {
      declare: false,
      ..Self::ok(body)
    }
  }

  /// What an honest host answers a request for a file holding `body`.
  ///
  /// That is all of it (`200`), the rest from the byte a range asks for (`206`), or `416` for a range that starts
  /// at or past its end.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ingest::testing::Reply;
  ///
  /// let whole = Reply::file(b"0123456789", None);
  /// assert_eq!((whole.status, whole.body.as_slice()), (200, &b"0123456789"[..]));
  ///
  /// let rest = Reply::file(b"0123456789", Some(7));
  /// assert_eq!((rest.status, rest.body.as_slice()), (206, &b"789"[..]));
  /// assert_eq!(rest.headers, [("content-range", "bytes 7-9/10".to_owned())]);
  ///
  /// assert_eq!(Reply::file(b"0123456789", Some(10)).status, 416);
  /// ```
  #[must_use]
  pub fn file(body: &[u8], range: Option<u64>) -> Self {
    let Some(start) = range else {
      return Self::ok(body);
    };

    match usize::try_from(start) {
      Ok(start) if start < body.len() => Self::part(body, start, start),
      _ => Self::status(416),
    }
  }
}

/// A handler shared by every connection of one [`Server`]: the reply to a request, given how many came before it.
type Handler = dyn Fn(&Seen, usize) -> Reply + Send + Sync;

/// A local HTTP/1.1 server that answers every request with what its handler returns.
///
/// It listens on a free port of `127.0.0.1`, answers each connection on a thread of its own, and closes the
/// connection after one reply. It keeps answering until the process ends, so a test starts the servers it needs and
/// drops them without stopping them.
///
/// # Examples
///
/// ```
/// use the_ingest::testing::{Reply, Server};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // The handler gets the request and its number (0 for the first): here the first request is refused.
/// let server = Server::start(|request, nth| match (request.path.as_str(), nth) {
///   (_, 0) => Reply::status(503),
///   ("/hello", _) => Reply::ok("hi"),
///   _ => Reply::status(404),
/// })?;
///
/// let url = format!("{}/hello", server.address());
/// assert!(ureq::get(&url).call().is_err());
/// assert_eq!(ureq::get(&url).call()?.into_body().read_to_string()?, "hi");
///
/// // Every request was remembered, in the order it arrived.
/// let paths: Vec<String> = server.seen().into_iter().map(|request| request.path).collect();
/// assert_eq!(paths, ["/hello", "/hello"]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Server {
  /// `http://127.0.0.1:<port>`.
  address: String,
  /// Every request answered so far, in the order it arrived, with its headers.
  seen: Arc<Mutex<Vec<(Seen, Heads)>>>,
}

/// The headers of one request: lowercase name and value.
type Heads = Vec<(String, String)>;

impl Server {
  /// Starts a server that answers with `handler(request, n)`, `n` being how many requests came before this one.
  ///
  /// # Errors
  ///
  /// The error of binding a local port, or of starting the server's thread.
  pub fn start(handler: impl Fn(&Seen, usize) -> Reply + Send + Sync + 'static) -> io::Result<Self> {
    Self::start_at(|_| handler)
  }

  /// As [`Server::start`], with the handler made from the server's own address.
  ///
  /// It is for replies that link back to the server (a listing page that names its next page, say).
  ///
  /// # Errors
  ///
  /// As [`Server::start`].
  pub fn start_at<H>(make: impl FnOnce(String) -> H) -> io::Result<Self>
  where
    H: Fn(&Seen, usize) -> Reply + Send + Sync + 'static,
  {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let address = format!("http://{}", listener.local_addr()?);
    let seen = Arc::new(Mutex::new(Vec::new()));

    let handler: Arc<Handler> = Arc::new(make(address.clone()));
    let log = Arc::clone(&seen);

    std::thread::Builder::new()
      .name("the-ingest test server".to_owned())
      .spawn(move || {
        for stream in listener.incoming() {
          let Ok(stream) = stream else { continue };

          let (log, handler) = (Arc::clone(&log), Arc::clone(&handler));

          // A connection that cannot get a thread is dropped: its client sees a broken connection.
          let _ = std::thread::Builder::new().spawn(move || answer(stream, &log, handler.as_ref()));
        }
      })?;

    Ok(Self { address, seen })
  }

  /// Starts an honest host of `files`, each a name and its bytes.
  ///
  /// `/<name>` is answered with the file, whole or from the byte a range asks for ([`Reply::file`]); any other path
  /// is a `404`.
  ///
  /// # Errors
  ///
  /// As [`Server::start`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ingest::testing::Server;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let server = Server::files([("S1.csv", "The cat sat.;1 2 3 4\n")])?;
  /// let reply = ureq::get(&format!("{}/S1.csv", server.address())).call()?;
  ///
  /// assert_eq!(reply.into_body().read_to_string()?, "The cat sat.;1 2 3 4\n");
  /// # Ok(())
  /// # }
  /// ```
  pub fn files<N, B>(files: impl IntoIterator<Item = (N, B)>) -> io::Result<Self>
  where
    N: AsRef<str>,
    B: Into<Vec<u8>>,
  {
    let files: Vec<(String, Vec<u8>)> = files
      .into_iter()
      .map(|(name, body)| (format!("/{}", name.as_ref()), body.into()))
      .collect();

    Self::start(move |request, _| {
      files
        .iter()
        .find(|(path, _)| *path == request.path)
        .map_or_else(|| Reply::status(404), |(_, body)| Reply::file(body, request.range))
    })
  }

  /// The server's address, `http://127.0.0.1:<port>`, with no trailing slash.
  #[must_use]
  pub fn address(&self) -> &str {
    &self.address
  }

  /// The value of header `name` on each request answered so far, in the order they arrived (`None` where absent).
  ///
  /// `name` is matched without regard to case.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ingest::testing::Server;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let server = Server::files([("a", "x")])?;
  /// ureq::get(&format!("{}/a", server.address())).header("x-key", "k1").call()?;
  /// ureq::get(&format!("{}/a", server.address())).call()?;
  ///
  /// assert_eq!(server.header("X-Key"), [Some("k1".to_owned()), None]);
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn header(&self, name: &str) -> Vec<Option<String>> {
    let name = name.to_ascii_lowercase();

    self
      .seen
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .iter()
      .map(|(_, heads)| {
        heads
          .iter()
          .find(|(key, _)| *key == name)
          .map(|(_, value)| value.clone())
      })
      .collect()
  }

  /// Every request answered so far, in the order it arrived.
  #[must_use]
  pub fn seen(&self) -> Vec<Seen> {
    self
      .seen
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .iter()
      .map(|(request, _)| request.clone())
      .collect()
  }
}

/// What a [`Server`] remembers of each request: its summary and its headers.
type Log = Mutex<Vec<(Seen, Heads)>>;

/// Answers the one request of a connection: reads it, records it in `log`, and sends what `handler` returns.
fn answer(mut stream: TcpStream, log: &Log, handler: &Handler) {
  let Ok((request, heads)) = read_request(&stream) else {
    return;
  };

  let nth = {
    let mut seen = log.lock().unwrap_or_else(PoisonError::into_inner);
    seen.push((request.clone(), heads));

    seen.len() - 1
  };

  let reply = handler(&request, nth);
  let mut head = format!("HTTP/1.1 {} X\r\nconnection: close\r\n", reply.status);

  if reply.declare {
    let length = reply.body.len() + reply.rest.iter().map(|(_, piece)| piece.len()).sum::<usize>();
    let _ = write!(head, "content-length: {length}\r\n");
  }

  for (name, value) in &reply.headers {
    let _ = write!(head, "{name}: {value}\r\n");
  }

  head.push_str("\r\n");

  // A client that hung up is no failure of the server: the test that made it hang up is watching the client.
  let _ = stream.write_all(head.as_bytes());
  let _ = stream.write_all(&reply.body);

  for (wait, piece) in reply.rest {
    let _ = stream.flush();
    wait();

    let _ = stream.write_all(&piece);
  }
}

/// Reads a request's first line and its headers, up to the empty line that ends them.
///
/// # Errors
///
/// The error of reading from the connection.
fn read_request(stream: &TcpStream) -> io::Result<(Seen, Heads)> {
  let mut reader = BufReader::new(stream.try_clone()?);
  let mut line = String::new();
  reader.read_line(&mut line)?;

  let path = line.split_whitespace().nth(1).unwrap_or("/").to_owned();
  let mut heads = Heads::new();

  loop {
    let mut header = String::new();

    if reader.read_line(&mut header)? == 0 || header.trim().is_empty() {
      break;
    }

    if let Some((name, value)) = header.split_once(':') {
      heads.push((name.trim().to_ascii_lowercase(), value.trim().to_owned()));
    }
  }

  // The last range header counts; every encoding asked for is kept, joined, so none hides another.
  let range = heads
    .iter()
    .rev()
    .find(|(name, _)| name == "range")
    .map(|(_, value)| value.to_ascii_lowercase())
    .and_then(|value| value.strip_prefix("bytes=")?.trim_end_matches('-').parse().ok());

  let encodings: Vec<&str> = heads
    .iter()
    .filter(|(name, _)| name == "accept-encoding")
    .map(|(_, value)| value.as_str())
    .collect();

  let encoding = (!encodings.is_empty()).then(|| encodings.join(", ").to_ascii_lowercase());

  Ok((Seen { path, range, encoding }, heads))
}

/// The SHA-256 of `bytes` as a host publishes it: lowercase hexadecimal.
///
/// # Examples
///
/// ```
/// use the_ingest::testing::sha256;
///
/// assert_eq!(sha256(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
/// ```
#[must_use]
pub fn sha256(bytes: &[u8]) -> String {
  hex(&Sha256::digest(bytes))
}
