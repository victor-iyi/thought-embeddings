//! Tests of the server's delay, silence, keep-alive and counters, spoken over plain TCP so no client library is in
//! the way.

use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::net::TcpStream;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use super::{Counts, Reply, Server};
use crate::test_support::TestResult;

/// How long a test waits for the server's own threads to finish what they were doing.
const SETTLE: Duration = Duration::from_secs(5);

/// A connection to `server` that gives up reading after `SETTLE`.
fn connect(server: &Server) -> Result<TcpStream, Box<dyn std::error::Error>> {
  let stream = TcpStream::connect(server.address().trim_start_matches("http://"))?;
  stream.set_read_timeout(Some(SETTLE))?;

  Ok(stream)
}

/// Sends `GET path` on `stream`, asking to close after it when `close` is set.
fn send(stream: &mut TcpStream, path: &str, close: bool) -> std::io::Result<()> {
  let connection = if close { "connection: close\r\n" } else { "" };

  stream.write_all(format!("GET {path} HTTP/1.1\r\nhost: test\r\n{connection}\r\n").as_bytes())
}

/// Reads one reply that declares its length: its head as text and its body.
fn read_reply(reader: &mut BufReader<TcpStream>) -> Result<(String, Vec<u8>), Box<dyn std::error::Error>> {
  let mut head = String::new();

  loop {
    let mut line = String::new();

    if reader.read_line(&mut line)? == 0 || line.trim().is_empty() {
      break;
    }

    head.push_str(&line.to_ascii_lowercase());
  }

  let length = head
    .lines()
    .find_map(|line| line.strip_prefix("content-length: "))
    .map_or(Ok(0), str::parse::<usize>)?;

  let mut body = vec![0; length];
  reader.read_exact(&mut body)?;

  Ok((head, body))
}

/// One request and its whole reply on a connection of its own.
fn fetch(server: &Server, path: &str) -> Result<(String, Vec<u8>), Box<dyn std::error::Error>> {
  let mut stream = connect(server)?;
  send(&mut stream, path, false)?;

  read_reply(&mut BufReader::new(stream))
}

/// Waits until `ready` holds for the server's counts, then returns them; the last counts if it never does.
fn settled(server: &Server, ready: impl Fn(&Counts) -> bool) -> Counts {
  let deadline = Instant::now() + SETTLE;

  loop {
    let counts = server.counts();

    if ready(&counts) || Instant::now() >= deadline {
      return counts;
    }

    std::thread::sleep(Duration::from_millis(2));
  }
}

/// A server of two files: `/a` holds 5 bytes and `/b` 7.
fn two_files() -> Result<Server, Box<dyn std::error::Error>> {
  Ok(Server::files([("a", "alpha"), ("b", "bravo!!")])?)
}

#[test]
fn requests_connections_and_body_bytes_are_counted_exactly() -> TestResult {
  let server = two_files()?;

  for path in ["/a", "/b", "/a"] {
    fetch(&server, path)?;
  }

  server.set_keep_alive(true);

  let mut stream = connect(&server)?;
  let mut reader = BufReader::new(stream.try_clone()?);

  for path in ["/a", "/b", "/a"] {
    send(&mut stream, path, false)?;

    let (head, _) = read_reply(&mut reader)?;
    assert!(head.contains("connection: keep-alive"), "{head}");
  }

  let counts = settled(&server, |counts| counts.bytes_sent == 34);

  assert_eq!(counts.connections, 4);
  assert_eq!(counts.requests, 6);
  assert_eq!(counts.bytes_sent, 2 * (5 + 7 + 5), "the bodies only, never a head");
  assert_eq!(server.seen().len(), 6);

  Ok(())
}

#[test]
fn a_fresh_server_still_closes_after_one_reply() -> TestResult {
  let server = two_files()?;
  let mut stream = connect(&server)?;
  send(&mut stream, "/a", false)?;

  let mut reader = BufReader::new(stream.try_clone()?);
  let (head, body) = read_reply(&mut reader)?;

  assert!(head.contains("connection: close"), "{head}");
  assert_eq!(body, b"alpha");

  // The server closed its side: nothing more can be read, whatever a second request says.
  let _ = send(&mut stream, "/b", false);

  assert_eq!(reader.read(&mut [0_u8; 8]).ok().unwrap_or(0), 0);
  assert_eq!(server.counts().requests, 1);

  Ok(())
}

#[test]
fn a_cut_reply_closes_even_with_keep_alive() -> TestResult {
  let server = Server::start(|_, _| Reply::cut(b"abc"))?;

  server.set_keep_alive(true);

  let mut stream = connect(&server)?;
  send(&mut stream, "/x", false)?;

  let mut text = String::new();
  stream.read_to_string(&mut text)?;

  assert!(text.to_ascii_lowercase().contains("connection: close"), "{text}");
  assert!(text.ends_with("abc"), "{text}");

  Ok(())
}

#[test]
fn a_delayed_reply_arrives_no_sooner_than_the_delay() -> TestResult {
  let server = two_files()?;
  let delay = Duration::from_millis(20);

  server.set_delay(delay);

  let started = Instant::now();
  let (_, body) = fetch(&server, "/a")?;

  assert_eq!(body, b"alpha");
  assert!(
    started.elapsed() >= delay,
    "the reply came after {:?}",
    started.elapsed()
  );

  Ok(())
}

#[test]
fn a_silent_host_answers_nothing_until_released_and_frees_its_thread_when_the_client_leaves() -> TestResult {
  let server = two_files()?;

  server.set_silent(true);

  let mut stream = connect(&server)?;
  stream.set_read_timeout(Some(Duration::from_millis(100)))?;
  send(&mut stream, "/a", false)?;

  let mut reader = BufReader::new(stream.try_clone()?);

  // A timed read gets nothing, while the server counts the request as in flight.
  let silent = reader.read(&mut [0_u8; 8]);
  assert!(
    matches!(&silent, Err(error) if matches!(error.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut)),
    "{silent:?}"
  );
  assert_eq!(settled(&server, |counts| counts.in_flight == 1).in_flight, 1);

  stream.set_read_timeout(Some(SETTLE))?;
  server.set_silent(false);

  let (head, body) = read_reply(&mut reader)?;

  assert!(head.starts_with("http/1.1 200"), "{head}");
  assert_eq!(body, b"alpha");
  assert_eq!(settled(&server, |counts| counts.in_flight == 0).in_flight, 0);

  // A second silent request whose client leaves frees its thread: the count comes back to zero.
  server.set_silent(true);

  let mut gone = connect(&server)?;
  send(&mut gone, "/b", false)?;

  assert_eq!(settled(&server, |counts| counts.in_flight == 1).in_flight, 1);

  drop(gone);

  assert_eq!(settled(&server, |counts| counts.in_flight == 0).in_flight, 0);
  assert_eq!(server.counts().requests, 2);

  Ok(())
}

#[test]
fn a_held_silent_request_closes_with_nothing_sent_after_its_hold() -> TestResult {
  let server = two_files()?;
  let hold = Duration::from_millis(30);

  server.set_silent(true);
  server.set_hold(Some(hold));

  let mut stream = connect(&server)?;
  let started = Instant::now();
  send(&mut stream, "/a", false)?;

  let mut received = Vec::new();
  stream.read_to_end(&mut received)?;

  assert!(received.is_empty(), "nothing is sent: {received:?}");
  assert!(started.elapsed() >= hold, "closed after {:?}", started.elapsed());
  assert_eq!(settled(&server, |counts| counts.in_flight == 0).in_flight, 0);
  assert_eq!(server.counts().bytes_sent, 0);

  Ok(())
}

#[test]
fn replies_in_flight_are_counted_per_path() -> TestResult {
  let barrier = Arc::new(Barrier::new(3));

  // Each reply sends its head, then holds its body until all three requests are being answered at once.
  let server = Server::start(move |_, _| {
    let barrier = Arc::clone(&barrier);

    Reply {
      rest: vec![(
        Box::new(move || {
          barrier.wait();
        }),
        b"x".to_vec(),
      )],
      ..Reply::ok("")
    }
  })?;

  std::thread::scope(|scope| {
    let server = &server;
    let clients: Vec<_> = ["/a", "/a", "/b?x=1"]
      .into_iter()
      .map(|path| {
        scope.spawn(move || {
          fetch(server, path)
            .map(|(_, body)| body)
            .map_err(|error| error.to_string())
        })
      })
      .collect();

    for client in clients {
      assert_eq!(client.join().ok().and_then(Result::ok), Some(b"x".to_vec()));
    }
  });

  let counts = settled(&server, |counts| counts.in_flight == 0 && counts.bytes_sent == 3);

  assert_eq!(counts.most_in_flight, 3);
  assert_eq!(counts.most_in_flight_per_path.get("/a"), Some(&2));
  assert_eq!(counts.most_in_flight_per_path.get("/b"), Some(&1));
  assert_eq!(counts.most_in_flight_per_path.len(), 2);
  assert_eq!(counts.in_flight, 0);

  Ok(())
}

#[test]
fn a_server_with_its_log_off_counts_every_request_and_keeps_none() -> TestResult {
  let server = Server::files([("a", "x")])?;
  server.set_log(false);

  for _ in 0..3 {
    let mut stream = connect(&server)?;
    send(&mut stream, "/a", true)?;
    let (head, body) = read_reply(&mut BufReader::new(stream))?;

    assert!(head.starts_with("http/1.1 200"), "{head}");
    assert_eq!(body, b"x");
  }

  assert_eq!(server.counts().requests, 3, "every request is counted");
  assert!(server.seen().is_empty(), "and none is kept");

  server.set_log(true);
  let mut stream = connect(&server)?;
  send(&mut stream, "/a", true)?;
  read_reply(&mut BufReader::new(stream))?;

  assert_eq!(server.seen().len(), 1, "kept again once the log is on");
  assert_eq!(server.counts().requests, 4);

  Ok(())
}
