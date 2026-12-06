//! A local HTTP server that answers as a test tells it to, and remembers what it was asked.

use std::fmt::Write as _;
use std::io::{self, BufRead as _, BufReader, Write as _};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use sha2::{Digest as _, Sha256};

use crate::fetch::hex;

mod reply;
mod state;
#[cfg(test)]
mod tests;

pub use reply::{Reply, Seen, Wait};
pub use state::Counts;
use state::{Silence, State};

// A long benchmark run sends many requests to one server; past this the log keeps counting but stops growing.
/// The most requests a [`Server`] remembers.
const LOG_MOST: usize = 1 << 16;

/// A handler shared by every connection of one [`Server`]: the reply to a request, given how many came before it.
type Handler = dyn Fn(&Seen, usize) -> Reply + Send + Sync;

/// A local HTTP/1.1 server that answers every request with what its handler returns.
///
/// It listens on a free port of `127.0.0.1`, answers each connection on a thread of its own, and closes the
/// connection after one reply (unless [`Server::set_keep_alive`] says otherwise). It keeps answering until the
/// process ends, so a test starts the servers it needs and drops them without stopping them.
///
/// A test can make it slow ([`Server::set_delay`]), make it go silent ([`Server::set_silent`]) and read what it
/// counted ([`Server::counts`]); each setting applies to the requests read after it.
///
/// # Examples
///
/// ```
/// use the_ingest::net::Client;
/// use the_ingest::testing::{Reply, Server};
/// use the_store::Cancel;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // The handler gets the request and its number (0 for the first): here the first request is refused.
/// let server = Server::start(|request, nth| match (request.path.as_str(), nth) {
///   (_, 0) => Reply::status(404),
///   ("/hello", _) => Reply::ok("hi"),
///   _ => Reply::status(404),
/// })?;
///
/// // A client of this crate, run on the async runtime from this thread.
/// let get = |url: String| {
///   let cancel = Cancel::new();
///   let flag = cancel.clone();
///
///   the_io::block_on(async move { Client::shared().get_bytes(&url, 64, &flag).await }, &cancel)
/// };
///
/// let url = format!("{}/hello", server.address());
/// assert!(get(url.clone())?.is_err());
/// assert_eq!(&get(url)??[..], b"hi");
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
  /// The requests answered so far, in the order they arrived, with their headers.
  seen: Arc<Log>,
  /// The settings and counters its connections share.
  state: Arc<State>,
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
    let seen = Arc::new(Mutex::new(Requests {
      kept: Vec::new(),
      total: 0,
      keeping: true,
    }));
    let state = Arc::new(State::new());

    let handler: Arc<Handler> = Arc::new(make(address.clone()));
    let (log, shared) = (Arc::clone(&seen), Arc::clone(&state));

    std::thread::Builder::new()
      .name("the-ingest test server".to_owned())
      .spawn(move || {
        for stream in listener.incoming() {
          let Ok(stream) = stream else { continue };

          let (log, handler, state) = (Arc::clone(&log), Arc::clone(&handler), Arc::clone(&shared));

          state.connected();

          // A connection that cannot get a thread is dropped: its client sees a broken connection.
          let _ = std::thread::Builder::new().spawn(move || serve(stream, &log, &state, handler.as_ref()));
        }
      })?;

    Ok(Self { address, seen, state })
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
  /// use the_ingest::net::Client;
  /// use the_ingest::testing::Server;
  /// use the_store::Cancel;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let server = Server::files([("S1.csv", "The cat sat.;1 2 3 4\n")])?;
  /// let url = format!("{}/S1.csv", server.address());
  /// let cancel = Cancel::new();
  ///
  /// let flag = cancel.clone();
  /// let body = the_io::block_on(async move { Client::shared().get_bytes(&url, 64, &flag).await }, &cancel)??;
  ///
  /// assert_eq!(&body[..], b"The cat sat.;1 2 3 4\n");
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
  /// use the_ingest::net::Client;
  /// use the_ingest::testing::Server;
  /// use the_store::Cancel;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let server = Server::files([("a", "x")])?;
  /// let url = format!("{}/a", server.address());
  /// let cancel = Cancel::new();
  ///
  /// for header in [Some(("x-key".to_owned(), "k1".to_owned())), None] {
  ///   let (url, flag, client) = (url.clone(), cancel.clone(), Client::shared().with_header(header));
  ///   the_io::block_on(async move { client.get_bytes(&url, 64, &flag).await }, &cancel)??;
  /// }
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
      .kept
      .iter()
      .map(|(_, heads)| {
        heads
          .iter()
          .find(|(key, _)| *key == name)
          .map(|(_, value)| value.clone())
      })
      .collect()
  }

  /// Makes every reply wait `delay` after its request was read, for the requests read from now on.
  ///
  /// The wait comes before the handler is asked, so a reply arrives no sooner than `delay` after the request.
  pub fn set_delay(&self, delay: Duration) {
    self.state.set_delay(delay);
  }

  /// Turns silent mode on or off, for the requests read from now on.
  ///
  /// A silent request is recorded and counted in flight, and then nothing is sent: its connection stays open until
  /// the client closes it, [`Server::set_hold`] runs out, or silent mode is turned off, when it is answered as
  /// usual. Its thread waits and looks for the client every few milliseconds; it never spins.
  pub fn set_silent(&self, silent: bool) {
    self.state.set_silent(silent);
  }

  /// Bounds silent mode: with `Some(hold)` a silent request closes with nothing sent after `hold`; `None`, the
  /// default, holds until the client leaves or silent mode is turned off.
  pub fn set_hold(&self, hold: Option<Duration>) {
    self.state.set_hold(hold);
  }

  /// Lets a connection serve more than one request, for the replies sent from now on; off by default.
  ///
  /// A reply with a declared length then says `connection: keep-alive`, and its connection waits for the next
  /// request until the client closes it or asks for `connection: close`. A reply without a declared length
  /// ([`Reply::cut`]) still closes. Handlers still count requests across connections.
  pub fn set_keep_alive(&self, keep_alive: bool) {
    self.state.set_keep_alive(keep_alive);
  }

  /// Turns the log of requests on (the default) or off, for the requests read from now on.
  ///
  /// Off, a request is still counted ([`Server::counts`]) but not kept, so [`Server::seen`] and [`Server::header`]
  /// leave it out. A benchmark that reads only the counts turns it off, so the log costs nothing it measures.
  pub fn set_log(&self, keeping: bool) {
    self.seen.lock().unwrap_or_else(PoisonError::into_inner).keeping = keeping;
  }

  /// What the server counted so far: requests, connections, body bytes and the replies in flight.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ingest::net::Client;
  /// use the_ingest::testing::Server;
  /// use the_store::Cancel;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let server = Server::files([("a", "x")])?;
  /// let (url, cancel) = (format!("{}/a", server.address()), Cancel::new());
  ///
  /// let flag = cancel.clone();
  /// the_io::block_on(async move { Client::shared().get_bytes(&url, 64, &flag).await }, &cancel)??;
  ///
  /// let counts = server.counts();
  /// assert_eq!((counts.requests, counts.connections, counts.bytes_sent, counts.in_flight), (1, 1, 1, 0));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn counts(&self) -> Counts {
    let requests = self.seen.lock().unwrap_or_else(PoisonError::into_inner).total;

    self.state.counts(u64::try_from(requests).unwrap_or(u64::MAX))
  }

  /// The requests answered so far, in the order they arrived: every one while the log is on, up to a bound.
  #[must_use]
  pub fn seen(&self) -> Vec<Seen> {
    self
      .seen
      .lock()
      .unwrap_or_else(PoisonError::into_inner)
      .kept
      .iter()
      .map(|(request, _)| request.clone())
      .collect()
  }
}

/// What a [`Server`] remembers of the requests it read.
struct Requests {
  /// Each request kept, with its headers, oldest first; at most [`LOG_MOST`].
  kept: Vec<(Seen, Heads)>,
  /// How many requests were read, kept or not.
  total: usize,
  /// Whether new requests are kept.
  keeping: bool,
}

impl std::fmt::Debug for Requests {
  fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    formatter
      .debug_struct("Requests")
      .field("kept", &self.kept.len())
      .field("total", &self.total)
      .finish_non_exhaustive()
  }
}

/// The requests of a [`Server`], shared by its connections.
type Log = Mutex<Requests>;

/// Serves a connection: reads each request, records it, and sends what `handler` returns, until the connection ends.
///
/// A connection ends after its first reply unless keep-alive is on and the reply and the request allow another.
fn serve(stream: TcpStream, log: &Log, state: &State, handler: &Handler) {
  let Ok(clone) = stream.try_clone() else {
    return;
  };

  let mut reader = BufReader::new(clone);
  let mut writer = stream;

  loop {
    let Ok(Some((request, heads))) = read_request(&mut reader) else {
      return;
    };

    let nth = {
      let mut seen = log.lock().unwrap_or_else(PoisonError::into_inner);

      if seen.keeping && seen.kept.len() < LOG_MOST {
        seen.kept.push((request.clone(), heads.clone()));
      }

      seen.total += 1;

      seen.total - 1
    };

    // Until it ends, whichever way, the request counts as in flight: through the delay and the silence too.
    let _in_flight = state.begin(&request.path);

    if state.is_silent() && state.stay_silent(&writer) == Silence::Over {
      return;
    }

    let delay = state.delay();

    if !delay.is_zero() {
      std::thread::sleep(delay);
    }

    let asked_to_close = heads
      .iter()
      .any(|(name, value)| name == "connection" && value.eq_ignore_ascii_case("close"));

    let reply = handler(&request, nth);
    let keep = state.keep_alive() && reply.declare && !asked_to_close;

    if !send(&mut writer, reply, keep, state) || !keep {
      return;
    }
  }
}

/// Writes `reply` to `stream`, its head saying whether the connection stays open; `false` once the client has gone.
fn send(stream: &mut TcpStream, reply: Reply, keep: bool, state: &State) -> bool {
  let connection = if keep { "keep-alive" } else { "close" };
  let mut head = format!("HTTP/1.1 {} X\r\nconnection: {connection}\r\n", reply.status);

  if reply.declare {
    let length = reply.body.len() + reply.rest.iter().map(|(_, piece)| piece.len()).sum::<usize>();
    let _ = write!(head, "content-length: {length}\r\n");
  }

  for (name, value) in &reply.headers {
    let _ = write!(head, "{name}: {value}\r\n");
  }

  head.push_str("\r\n");

  // A client that hung up is no failure of the server: the test that made it hang up is watching the client.
  let mut alive = stream.write_all(head.as_bytes()).is_ok();

  alive &= write_counted(stream, &reply.body, state);

  // Once the client has gone, the rest is not sent: the request ends, and stops counting in flight, at once.
  for (wait, piece) in reply.rest {
    if !alive {
      break;
    }

    let _ = stream.flush();
    wait();

    alive &= write_counted(stream, &piece, state);
  }

  alive
}

// Counted before the write, and taken back if it fails: a client that has read the bytes then never sees a count
// that is still short of them.
/// Writes a piece of a body and counts it; `false` if the client had gone.
fn write_counted(stream: &mut TcpStream, piece: &[u8], state: &State) -> bool {
  state.sent(piece.len());

  if stream.write_all(piece).is_ok() {
    return true;
  }

  state.unsent(piece.len());

  false
}

/// Reads a request's first line and its headers, up to the empty line that ends them; `None` when the client closed
/// the connection before it sent another.
///
/// # Errors
///
/// The error of reading from the connection.
fn read_request(reader: &mut BufReader<TcpStream>) -> io::Result<Option<(Seen, Heads)>> {
  let mut line = String::new();

  if reader.read_line(&mut line)? == 0 {
    return Ok(None);
  }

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

  // The last range header counts, by its first byte (`bytes=5-` and `bytes=5-9` both start at 5); every encoding asked
  // for is kept, joined, so none hides another.
  let range = heads
    .iter()
    .rev()
    .find(|(name, _)| name == "range")
    .map(|(_, value)| value.to_ascii_lowercase())
    .and_then(|value| value.strip_prefix("bytes=")?.split('-').next()?.trim().parse().ok());

  let encodings: Vec<&str> = heads
    .iter()
    .filter(|(name, _)| name == "accept-encoding")
    .map(|(_, value)| value.as_str())
    .collect();

  let encoding = (!encodings.is_empty()).then(|| encodings.join(", ").to_ascii_lowercase());

  Ok(Some((Seen { path, range, encoding }, heads)))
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
