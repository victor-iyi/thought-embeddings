//! The request parser never panics, the limits hold, an unknown path is 404, the request checks refuse what they must,
//! off loopback a token is required, and no response carries an `Access-Control-Allow-*` header. The transport keeps
//! connections alive and answers their requests in order, closes an idle one quietly, holds no thread per
//! connection, and keeps cheap answers quick while heavy reads, a slow tier or a long prefetch are in flight.

mod support;

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use proptest::prelude::*;
use support::{Checked, Events, Failure, PATIENCE, Reply, exchange, get, in_child, options, parse_reply, serve};
use the_dash::http::request::{HEAD_LIMIT, decode, parse_head, read_request};
use the_dash::http::{DashOptions, Limits, TOKEN_PARAM};
use the_runs::testing::{self, Ending, Synthetic};
use the_store::io::Lane;
use the_store::testing::tier::{Probe, SlowTier};
use the_store::{Cancel, Determinism, DirTier, Producer, Recipe, Store};

/// The variable that tells a child process of this binary which test it runs.
const CHILD: &str = "THE_DASH_HTTP_CHILD";

/// The next reply on a kept-alive connection: its head, then its `Content-Length` bytes. `pending` holds what was
/// read past the reply, for the next one.
fn next_reply(stream: &mut impl Read, pending: &mut Vec<u8>) -> Result<Reply, Failure> {
  let mut chunk = [0_u8; 4096];

  let end = loop {
    if let Some(end) = pending.windows(4).position(|window| window == b"\r\n\r\n") {
      break end + 4;
    }

    let read = stream.read(&mut chunk)?;

    if read == 0 {
      return Err("the connection closed before a reply".into());
    }

    pending.extend_from_slice(&chunk[..read]);
  };

  let head = parse_reply(&pending[..end])?;
  let length: usize = head.header("content-length").ok_or("a length")?.parse()?;

  while pending.len() < end + length {
    let read = stream.read(&mut chunk)?;

    if read == 0 {
      return Err("the connection closed inside a reply".into());
    }

    pending.extend_from_slice(&chunk[..read]);
  }

  let reply = parse_reply(&pending[..end + length])?;
  pending.drain(..end + length);

  Ok(reply)
}

/// A connection to `address` that has had one `GET path` answered and stays open.
fn kept_alive(address: &str, path: &str) -> Result<TcpStream, Failure> {
  let mut stream = TcpStream::connect(address)?;
  stream.set_read_timeout(Some(PATIENCE))?;
  stream.write_all(format!("GET {path} HTTP/1.1\r\nHost: {address}\r\n\r\n").as_bytes())?;

  let reply = next_reply(&mut stream, &mut Vec::new())?;

  if reply.status != 200 {
    return Err(format!("{path} answered {}", reply.status).into());
  }

  Ok(stream)
}

/// The threads of this process, where the system says.
fn threads() -> Option<usize> {
  if let Ok(tasks) = std::fs::read_dir("/proc/self/task") {
    return Some(tasks.count());
  }

  // macOS lists one line per thread, after a header.
  let listed = std::process::Command::new("ps")
    .args(["-M", "-p", &std::process::id().to_string()])
    .output()
    .ok()?;

  listed.status.success().then(|| {
    String::from_utf8_lossy(&listed.stdout)
      .lines()
      .count()
      .saturating_sub(1)
  })
}

/// A store at `root` holding one stopped run of two segments, read through a tier on `drive` whose every call takes
/// `latency`; the run's key and the tier's probe.
fn slow_store(
  root: &std::path::Path,
  drive: &std::path::Path,
  seed: u64,
  latency: Duration,
) -> Result<(Store, String, Probe), Failure> {
  let spec = Synthetic {
    ending: Ending::Stopped,
    segments: 2,
    seed,
    ..Synthetic::default()
  };
  let run = testing::run(&Store::open(root)?, &spec)?;
  let probe = Probe::new(latency);
  let store = Store::open(root)?.with_remote(SlowTier::new(DirTier::open(drive)?, probe.clone()));

  Ok((store, run.to_hex(), probe))
}

/// `GET path` on a thread of its own; the reply's status and when it came.
fn get_on_thread(address: &str, path: String) -> std::thread::JoinHandle<Result<(u16, Instant), String>> {
  let address = address.to_owned();

  std::thread::spawn(move || {
    let reply = get(&address, &path).map_err(|error| error.to_string())?;

    Ok((reply.status, Instant::now()))
  })
}

proptest! {
  #[test]
  fn the_parser_never_panics_on_any_bytes(bytes in proptest::collection::vec(any::<u8>(), 0..2048)) {
    let _ = parse_head(&bytes);
    let _ = read_request(&mut bytes.as_slice());
  }

  #[test]
  fn the_parser_never_panics_on_request_shaped_text(
    method in "[A-Z]{0,8}",
    target in "[ -~]{0,64}",
    headers in proptest::collection::vec(("[!-~]{0,16}", "[ -~]{0,32}"), 0..8),
    body in proptest::collection::vec(any::<u8>(), 0..64),
  ) {
    let mut raw = format!("{method} {target} HTTP/1.1\r\n");

    for (name, value) in &headers {
      let _ = write!(raw, "{name}: {value}\r\n");
    }

    raw.push_str("\r\n");
    let mut bytes = raw.into_bytes();
    bytes.extend_from_slice(&body);

    let _ = parse_head(&bytes);
    let _ = read_request(&mut bytes.as_slice());
  }

  #[test]
  fn percent_decoding_never_panics(text in "[%0-9a-fA-F+/ -~]{0,64}") {
    let _ = decode(&text, true);
    let _ = decode(&text, false);
  }

  #[test]
  fn a_well_formed_request_reads_back(
    segments in proptest::collection::vec("[a-z0-9]{1,8}", 1..5),
    key in "[a-z]{1,8}",
    value in "[a-z0-9]{0,8}",
  ) {
    let raw = format!("GET /{}?{key}={value} HTTP/1.1\r\nHost: h\r\n\r\n", segments.join("/"));
    let request = parse_head(raw.as_bytes()).map_err(|error| TestCaseError::fail(error.to_string()))?;

    prop_assert_eq!(&request.segments, &segments);
    prop_assert_eq!(request.param(&key), Some(value.as_str()));
    prop_assert_eq!(request.header("host"), Some("h"));
  }
}

#[test]
fn an_unknown_path_is_404_and_a_known_one_is_served() -> Checked {
  let root = tempfile::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  for path in ["/nothing", "/api/nothing", "/assets/none.js", "/api/runs/a/b/c/d"] {
    assert_eq!(get(&address, path)?.status, 404, "{path}");
  }

  assert_eq!(get(&address, "/api/meta")?.status, 200);
  assert_eq!(get(&address, "/")?.status, 200, "the page");

  let page = get(&address, "/assets/styles/tokens.css")?;
  let etag = page.header("etag").ok_or("an ETag")?.to_owned();
  assert_eq!(page.header("cache-control"), Some("no-cache"));

  let again = exchange(
    &address,
    format!("GET /assets/styles/tokens.css HTTP/1.1\r\nHost: {address}\r\nIf-None-Match: {etag}\r\n\r\n").as_bytes(),
  )?;
  assert_eq!(again.status, 304, "the ETag is the bytes' hash and answers unchanged");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_head_past_eight_kib_is_refused_and_a_body_past_its_limit_too() -> Checked {
  let root = tempfile::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  let filler = "a".repeat(HEAD_LIMIT);
  let large = exchange(
    &address,
    format!("GET /api/meta HTTP/1.1\r\nHost: {address}\r\nX-Filler: {filler}\r\n\r\n").as_bytes(),
  )?;
  assert_eq!(large.status, 431);

  let body = exchange(
    &address,
    format!("POST /api/runs/x/control HTTP/1.1\r\nHost: {address}\r\nContent-Length: 100000\r\n\r\n").as_bytes(),
  )?;
  assert_eq!(body.status, 413);

  dashboard.stop()?;

  Ok(())
}

#[test]
fn connections_past_the_limit_are_refused_and_a_silent_one_times_out() -> Checked {
  let root = tempfile::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let options = the_dash::http::DashOptions {
    limits: Limits {
      connections: 3,
      workers: 2,
      read_timeout: Duration::from_millis(1500),
      ..options().limits
    },
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;

  // Three connections that say nothing hold every place.
  let silent: Vec<TcpStream> = (0..3).map(|_| TcpStream::connect(&address)).collect::<Result<_, _>>()?;
  std::thread::sleep(Duration::from_millis(200));

  assert_eq!(get(&address, "/api/meta")?.status, 503, "a fourth is refused");

  // Each silent one is answered and closed once its read timeout passes.
  for mut stream in silent {
    stream.set_read_timeout(Some(Duration::from_secs(10)))?;
    let mut answer = Vec::new();
    stream.read_to_end(&mut answer)?;

    assert_eq!(support::parse_reply(&answer)?.status, 400, "timed out");
  }

  assert_eq!(get(&address, "/api/meta")?.status, 200, "the places are free again");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_client_that_sends_a_byte_at_a_time_is_cut_off_within_the_read_timeout() -> Checked {
  let root = tempfile::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let timeout = Duration::from_millis(1500);
  let options = the_dash::http::DashOptions {
    limits: Limits {
      read_timeout: timeout,
      ..options().limits
    },
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;

  // A head that never ends, sent one byte every 300 ms: each byte arrives well inside the timeout.
  let mut stream = TcpStream::connect(&address)?;
  let mut writer = stream.try_clone()?;
  let done = Arc::new(AtomicBool::new(false));
  let dripping = {
    let done = Arc::clone(&done);

    std::thread::spawn(move || {
      let head = b"GET /api/meta HTTP/1.1\r\nX-Slow: ";

      for byte in head.iter().chain(std::iter::repeat(&b'a')).take(100) {
        if done.load(Ordering::SeqCst) || writer.write_all(&[*byte]).is_err() {
          break;
        }

        std::thread::sleep(Duration::from_millis(300));
      }
    })
  };

  let started = Instant::now();
  stream.set_read_timeout(Some(Duration::from_secs(60)))?;
  let mut answer = Vec::new();
  let _ = stream.read_to_end(&mut answer);
  let took = started.elapsed();

  done.store(true, Ordering::SeqCst);
  let _ = dripping.join();

  assert_eq!(support::parse_reply(&answer)?.status, 400, "timed out");
  assert!(
    took < timeout * 3,
    "the request is cut off by its deadline, not after the client stops: {took:?}"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_host_other_than_the_bound_address_is_403_and_localhost_is_served() -> Checked {
  let root = tempfile::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;
  let port = dashboard.address().port();

  for host in [
    "evil.example".to_owned(),
    format!("evil.example:{port}"),
    format!("127.0.0.1:{}", port.wrapping_add(1)),
    String::new(),
  ] {
    let reply = exchange(
      &address,
      format!("GET /api/meta HTTP/1.1\r\nHost: {host}\r\n\r\n").as_bytes(),
    )?;
    assert_eq!(reply.status, 403, "Host `{host}`");
  }

  let without = exchange(&address, b"GET /api/meta HTTP/1.1\r\n\r\n")?;
  assert_eq!(without.status, 403, "no Host at all");

  let named = exchange(
    &address,
    format!("GET /api/meta HTTP/1.1\r\nHost: localhost:{port}\r\n\r\n").as_bytes(),
  )?;
  assert_eq!(named.status, 200);

  dashboard.stop()?;

  Ok(())
}

#[test]
fn with_a_url_token_every_request_must_carry_it() -> Checked {
  let root = tempfile::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let options = the_dash::http::DashOptions {
    token: Some("0123456789abcdef".to_owned()),
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;

  assert!(
    dashboard.url().contains("token=0123456789abcdef"),
    "the URL to open carries it"
  );
  assert_eq!(get(&address, "/api/meta")?.status, 401, "none");
  assert_eq!(
    get(&address, &format!("/api/meta?{TOKEN_PARAM}=wrong"))?.status,
    401,
    "a wrong one"
  );

  let given = get(&address, &format!("/?{TOKEN_PARAM}=0123456789abcdef"))?;
  assert_eq!(given.status, 200);

  let cookie = given
    .header("set-cookie")
    .ok_or("the page sets the token as a cookie")?;
  assert!(
    cookie.contains("HttpOnly") && cookie.contains("SameSite=Strict"),
    "{cookie}"
  );

  let pair = cookie.split(';').next().ok_or("a pair")?;
  let by_cookie = exchange(
    &address,
    format!("GET /api/meta HTTP/1.1\r\nHost: {address}\r\nCookie: {pair}\r\n\r\n").as_bytes(),
  )?;
  assert_eq!(by_cookie.status, 200, "the page's own requests carry the cookie");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn no_response_carries_a_cross_origin_permission_and_options_is_405() -> Checked {
  let root = tempfile::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  let mut replies = Vec::new();

  for raw in [
    format!("GET /api/meta HTTP/1.1\r\nHost: {address}\r\nOrigin: http://evil.example\r\n\r\n"),
    format!(
      "OPTIONS /api/runs/x/control HTTP/1.1\r\nHost: {address}\r\nOrigin: http://evil.example\r\n\
       Access-Control-Request-Method: POST\r\n\r\n"
    ),
    format!("POST /api/runs/x/control HTTP/1.1\r\nHost: {address}\r\nOrigin: http://evil.example\r\n\r\n"),
    format!("GET /nothing HTTP/1.1\r\nHost: {address}\r\n\r\n"),
    format!("GET / HTTP/1.1\r\nHost: {address}\r\n\r\n"),
    format!("DELETE /api/meta HTTP/1.1\r\nHost: {address}\r\n\r\n"),
  ] {
    replies.push(exchange(&address, raw.as_bytes())?);
  }

  assert_eq!(replies[1].status, 405, "no preflight is answered");
  assert_eq!(replies[5].status, 405);

  for reply in &replies {
    assert!(
      reply
        .headers
        .iter()
        .all(|(name, _)| !name.starts_with("access-control-allow")),
      "{:?}",
      reply.headers
    );
  }

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_request_cut_short_is_answered_400() -> Checked {
  let root = tempfile::tempdir()?;
  let store = the_store::Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  let mut stream = TcpStream::connect(&address)?;
  stream.write_all(b"GET /api/meta HTTP/1.1\r\nHost: ")?;
  stream.shutdown(std::net::Shutdown::Write)?;

  let mut answer = Vec::new();
  stream.set_read_timeout(Some(Duration::from_secs(10)))?;
  stream.read_to_end(&mut answer)?;
  assert_eq!(support::parse_reply(&answer)?.status, 400);

  let garbage = exchange(&address, b"\x00\x01\x02 / HTTP/9\r\n\r\n")?;
  assert_eq!(garbage.status, 400);

  dashboard.stop()?;

  Ok(())
}

#[test]
fn the_server_starts_no_thread_per_connection() -> Checked {
  in_child(CHILD, "the_server_starts_no_thread_per_connection", &[], || {
    /// Connections kept open and idle.
    const IDLE: usize = 64;

    let root = tempfile::tempdir()?;
    let store = Store::open(root.path())?;
    let options = DashOptions {
      limits: Limits {
        connections: 2 * IDLE,
        ..options().limits
      },
      ..options()
    };
    let (dashboard, address) = serve(&store, &options)?;

    // The runtime and the call lane are up before the count.
    assert_eq!(get(&address, "/api/runs")?.status, 200);
    let before = threads();

    let idle = (0..IDLE)
      .map(|_| kept_alive(&address, "/api/meta"))
      .collect::<Result<Vec<_>, _>>()?;
    let after = threads();

    assert_eq!(
      get(&address, "/api/meta")?.status,
      200,
      "answered beside {IDLE} idle connections"
    );

    if let (Some(before), Some(after)) = (before, after) {
      assert!(
        after < before + IDLE / 4,
        "{IDLE} idle connections took threads: {before} before, {after} after"
      );
    }

    drop(idle);
    dashboard.stop()?;

    Ok(())
  })
}

#[test]
fn a_stopped_server_refuses_new_connections_and_ends_its_streams() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  let mut events = Events::open(&address, "runs=", None)?;
  let mut idle = kept_alive(&address, "/api/meta")?;

  let started = Instant::now();
  dashboard.stop()?;
  let _ = events.until(Instant::now() + PATIENCE, |_| false);

  assert!(
    started.elapsed() < PATIENCE / 2,
    "the stream ended with the server: {:?}",
    started.elapsed()
  );

  let mut rest = Vec::new();
  let _ = idle.read_to_end(&mut rest);
  assert!(rest.is_empty(), "the idle connection is closed with nothing more said");

  // A new connection is refused, or closed unanswered.
  if let Ok(mut late) = TcpStream::connect(&address) {
    late.set_read_timeout(Some(PATIENCE))?;
    let _ = late.write_all(format!("GET /api/meta HTTP/1.1\r\nHost: {address}\r\n\r\n").as_bytes());

    let mut answer = Vec::new();
    let _ = late.read_to_end(&mut answer);
    assert!(answer.is_empty(), "a stopped server answers nothing");
  }

  Ok(())
}

#[test]
fn ten_requests_on_one_kept_alive_connection_are_answered_in_order() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  let files: Vec<(&str, &[u8])> = the_dash::assets::FILES
    .iter()
    .filter(|(path, _)| {
      !std::path::Path::new(path)
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("html"))
    })
    .take(10)
    .copied()
    .collect();
  assert_eq!(files.len(), 10);

  let mut stream = TcpStream::connect(&address)?;
  stream.set_read_timeout(Some(PATIENCE))?;

  // All ten written at once, before any reply is read.
  let mut raw = String::new();
  for (path, _) in &files {
    let _ = write!(raw, "GET /assets/{path} HTTP/1.1\r\nHost: {address}\r\n\r\n");
  }
  stream.write_all(raw.as_bytes())?;

  let mut pending = Vec::new();
  for (path, bytes) in &files {
    let reply = next_reply(&mut stream, &mut pending)?;

    assert_eq!(reply.status, 200, "{path}");
    assert!(reply.body == *bytes, "{path} answered with its own bytes, in order");
  }

  assert!(pending.is_empty(), "nothing past the tenth reply");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn an_idle_kept_alive_connection_is_closed_quietly_after_the_deadline() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let timeout = Duration::from_millis(600);
  let options = DashOptions {
    limits: Limits {
      read_timeout: timeout,
      ..options().limits
    },
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;

  let mut stream = kept_alive(&address, "/api/meta")?;
  let started = Instant::now();
  let mut rest = Vec::new();
  stream.read_to_end(&mut rest)?;
  let took = started.elapsed();

  assert!(
    rest.is_empty(),
    "closed with nothing said: {}",
    String::from_utf8_lossy(&rest)
  );
  assert!(took >= timeout / 2, "kept alive a while: {took:?}");
  assert!(took < timeout * 4, "closed by the deadline: {took:?}");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_refusal_after_a_kept_alive_answer_follows_that_answer_whole() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  let mut stream = TcpStream::connect(&address)?;
  stream.set_read_timeout(Some(PATIENCE))?;
  stream.write_all(format!("GET /api/meta HTTP/1.1\r\nHost: {address}\r\n\r\n\x00\x01 / HTTP/9\r\n\r\n").as_bytes())?;

  let mut bytes = Vec::new();
  stream.read_to_end(&mut bytes)?;

  let mut pending = Vec::new();
  let meta = next_reply(&mut bytes.as_slice(), &mut pending)?;
  assert_eq!(meta.status, 200);
  assert!(meta.json().is_ok(), "the first answer is whole: {}", meta.text());

  let refusal = parse_reply(&pending)?;
  assert_eq!(refusal.status, 400, "then the refusal of the malformed head");
  assert_eq!(refusal.header("connection"), Some("close"));
  assert!(refusal.json()?["error"].is_string());

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_stream_asked_on_a_kept_alive_connection_follows_the_earlier_answer() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  testing::run(
    &store,
    &Synthetic {
      ending: Ending::Stopped,
      seed: 931,
      ..Synthetic::default()
    },
  )?;
  let (dashboard, address) = serve(&store, &options())?;

  let mut stream = kept_alive(&address, "/api/meta")?;
  stream.write_all(format!("GET /api/stream?runs= HTTP/1.1\r\nHost: {address}\r\n\r\n").as_bytes())?;

  let deadline = Instant::now() + PATIENCE;
  let mut bytes = Vec::new();
  let mut chunk = [0_u8; 4096];

  while !String::from_utf8_lossy(&bytes).contains("\nevent: ") && Instant::now() < deadline {
    let read = stream.read(&mut chunk)?;

    if read == 0 {
      break;
    }

    bytes.extend_from_slice(&chunk[..read]);
  }

  let head = parse_reply(&bytes)?;
  let text = String::from_utf8_lossy(&head.body);

  assert_eq!(head.status, 200);
  assert_eq!(head.header("content-type"), Some("text/event-stream"));
  assert!(text.contains("\nevent: "), "a message came on the stream: {text}");

  drop(stream);
  dashboard.stop()?;

  Ok(())
}

#[test]
fn every_route_answers_with_no_store_call_on_a_runtime_worker() -> Checked {
  let (root, drive, theirs) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
  let spec = Synthetic {
    ending: Ending::Stopped,
    segments: 1,
    seed: 940,
    ..Synthetic::default()
  };

  // A run on this machine, one finished in a plan, and an artifact the other machine pushed.
  let other = Store::open(theirs.path())?.with_remote(DirTier::open(drive.path())?);
  let pushed = testing::run(&other, &spec)?;
  let first = the_runs::artifacts::segment_recipe(&pushed, 0, None, testing::EPOCH)?.key();
  other.push_one(&first)?;

  let store = Store::open(root.path())?.with_remote(DirTier::open(drive.path())?);
  let run = testing::run(&store, &spec)?;
  let finished = Synthetic {
    seed: 941,
    ..Synthetic::default()
  };
  testing::plan(&store, std::slice::from_ref(&finished))?;

  let (dashboard, address) = serve(&store, &options())?;
  let (id, other_id) = (run.to_hex(), testing::key(&finished)?.to_hex());

  // Every route of the table, and what it answered before the server moved onto the runtime.
  let mut routes: Vec<(String, u16)> = [
    ("/", 200),
    ("/assets/app.js", 200),
    ("/assets/none.js", 404),
    ("/nothing", 404),
    ("/api/meta", 200),
    ("/api/now", 200),
    ("/api/runs", 200),
    ("/api/devices", 200),
    ("/api/models", 200),
    ("/api/library", 200),
    ("/api/store", 200),
    ("/api/matrix?plan=plan.demo.demo.loso", 200),
    ("/api/matrix", 400),
    ("/api/diff", 400),
    ("/api/pair", 400),
    ("/api/nothing", 404),
    ("/api/runs/nothing", 404),
    ("/api/runs/nothing/verify", 404),
    ("/api/runs/nothing/report", 404),
    ("/api/runs/nothing/series", 404),
  ]
  .iter()
  .map(|(path, status)| ((*path).to_owned(), *status))
  .collect();

  // The synthetic run has no held-out report and no score of its own.
  routes.push((format!("/api/runs/{id}/report"), 404));
  routes.push((format!("/api/pair?a={id}&b={other_id}&label=synthetic"), 404));

  for tail in [
    "",
    "/series?names=loss/total",
    "/cards",
    "/system",
    "/events",
    "/lineage",
    "/verify",
    "/export?format=csv",
    "/export?format=tfevents",
    "/export?format=json",
  ] {
    routes.push((format!("/api/runs/{id}{tail}"), 200));
  }

  routes.push((format!("/api/runs/{id}/export"), 400));
  routes.push((format!("/api/diff?runs={id},{other_id}"), 200));
  routes.push((format!("/api/artifacts/{}", first.to_hex()), 200));
  routes.push(("/api/artifacts/ffffffff".to_owned(), 404));

  // A store call on a runtime thread panics in a debug build, which drops the connection unanswered.
  let mut wrong = Vec::new();
  for (path, status) in &routes {
    let reply = get(&address, path)?;

    if reply.status != *status {
      wrong.push(format!("{path}: {} (wanted {status}) {}", reply.status, reply.text()));
    }
  }

  let head = exchange(
    &address,
    format!("HEAD /api/runs HTTP/1.1\r\nHost: {address}\r\n\r\n").as_bytes(),
  )?;
  assert_eq!(head.status, 200);
  assert!(head.body.is_empty(), "a HEAD answer has no body");

  let post = support::post(
    &address,
    &format!("/api/runs/{id}/control"),
    r#"{"request":"resume"}"#,
    Some(&format!("http://{address}")),
    Some("wrong"),
  )?;
  assert_eq!(post.status, 403, "{}", post.text());

  assert!(wrong.is_empty(), "{wrong:#?}");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_cheap_route_answers_while_every_heavy_permit_is_held_by_a_slow_read() -> Checked {
  /// Each tier call's latency.
  const LATENCY: Duration = Duration::from_millis(400);
  /// Verifies asked at once: twice the default permits.
  const VERIFIES: usize = 8;

  let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
  let (store, id, probe) = slow_store(root.path(), drive.path(), 950, LATENCY)?;
  let (dashboard, address) = serve(&store, &options())?;

  let verifies: Vec<_> = (0..VERIFIES)
    .map(|_| get_on_thread(&address, format!("/api/runs/{id}/verify")))
    .collect();

  // Every permit is taken by now, and the reads wait on the tier.
  std::thread::sleep(LATENCY / 4);

  let runs = get(&address, "/api/runs")?;
  let runs_done = Instant::now();
  let asset = get(&address, "/assets/app.js")?;
  let asset_done = Instant::now();

  let mut first_verify = None::<Instant>;
  for verify in verifies {
    let (status, done) = verify.join().map_err(|_| "a client panicked")??;

    assert_eq!(status, 200);
    first_verify = Some(first_verify.map_or(done, |first| first.min(done)));
  }

  let first_verify = first_verify.ok_or("a verify")?;

  assert_eq!(runs.status, 200);
  assert_eq!(asset.status, 200);
  assert!(probe.total() > 0, "the verifies read the slow tier");
  assert!(runs_done < first_verify, "the run list came before any verify");
  assert!(asset_done < first_verify, "the asset came before any verify");

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_cheap_route_completes_while_a_16_key_prefetch_runs() -> Checked {
  in_child(
    CHILD,
    "a_cheap_route_completes_while_a_16_key_prefetch_runs",
    &[("THE_IO_CALLS", "3")],
    || {
      /// Keys the prefetch fetches.
      const KEYS: usize = 16;
      /// Each tier call's latency.
      const LATENCY: Duration = Duration::from_millis(40);

      let (made, drive, root) = (tempfile::tempdir()?, tempfile::tempdir()?, tempfile::tempdir()?);
      let maker = Store::open(made.path())?.with_remote(DirTier::open(drive.path())?);
      let mut keys = Vec::new();

      for index in 0..KEYS {
        let recipe = Recipe::new("demo.prefetched", Producer::built_in("dash-test", "1")).params(&index)?;
        let (made, _) = maker.get_or_create(&recipe, Determinism::Exact, |dir| {
          Ok(std::fs::write(dir.join("x.bin"), [7_u8; 64])?)
        })?;
        keys.push(made.key());
      }

      let probe = Probe::new(LATENCY);
      let store = Store::open(root.path())?.with_remote(SlowTier::new(DirTier::open(drive.path())?, probe.clone()));
      let (dashboard, address) = serve(&store, &options())?;

      let prefetch = {
        let store = store.clone();

        std::thread::spawn(move || -> Result<Instant, String> {
          store
            .prefetch(&keys, &Cancel::new())
            .map_err(|error| error.to_string())?;

          Ok(Instant::now())
        })
      };

      // The prefetch holds its one long-call permit by now.
      std::thread::sleep(LATENCY * 2);

      let runs = get(&address, "/api/runs")?;
      let runs_done = Instant::now();

      let cancel = Cancel::new();
      let short = the_io::block_on(the_io::blocking(Lane::Call, &cancel, |_| 42), &cancel)??;
      let short_done = Instant::now();

      let prefetched = prefetch.join().map_err(|_| "the prefetch panicked")??;

      assert_eq!(runs.status, 200);
      assert_eq!(short, 42);
      assert!(probe.total() >= KEYS as u64, "every key was asked of the slow tier");
      assert!(runs_done < prefetched, "the run list came before the prefetch ended");
      assert!(
        short_done < prefetched,
        "a short call-lane job ran before the prefetch ended"
      );

      dashboard.stop()?;

      Ok(())
    },
  )
}

#[test]
fn cheap_routes_and_streams_are_unaffected_at_one_runtime_worker() -> Checked {
  in_child(
    CHILD,
    "cheap_routes_and_streams_are_unaffected_at_one_runtime_worker",
    &[("THE_IO_WORKERS", "1")],
    || {
      /// Each tier call's latency: a verify asks the tier three times, one after another.
      const LATENCY: Duration = Duration::from_millis(2000);
      /// The bound every cheap answer and the stream's message come within: below one tier call. The stream's
      /// first message waits for the tailer's next scan, at most a second away.
      const BOUND: Duration = Duration::from_millis(1900);
      /// Heavy reads in flight: more than the default permits.
      const VERIFIES: usize = 5;

      let (root, drive) = (tempfile::tempdir()?, tempfile::tempdir()?);
      let (store, id, _) = slow_store(root.path(), drive.path(), 960, LATENCY)?;
      let (dashboard, address) = serve(&store, &options())?;

      let verifies: Vec<_> = (0..VERIFIES)
        .map(|_| get_on_thread(&address, format!("/api/runs/{id}/verify")))
        .collect();
      std::thread::sleep(Duration::from_millis(100));

      let started = Instant::now();
      assert_eq!(get(&address, "/assets/app.js")?.status, 200);
      assert_eq!(get(&address, "/api/meta")?.status, 200);
      let cheap = started.elapsed();

      let started = Instant::now();
      let mut events = Events::open(&address, "runs=", None)?;
      let message = events.next(Instant::now() + PATIENCE);
      let streamed = started.elapsed();

      assert!(message.is_some(), "a message came on the stream");
      assert!(cheap < BOUND, "an asset and the meta came in {cheap:?}");
      assert!(streamed < BOUND, "the stream's first message came in {streamed:?}");

      drop(events);

      // The heavy reads are this test's load, not its subject: with one thread in the global pool they queue past
      // a client's patience, and the stop ends them.
      dashboard.stop()?;

      for verify in verifies {
        verify.join().map_err(|_| "a client panicked")?.ok();
      }

      Ok(())
    },
  )
}

#[test]
fn a_body_that_follows_its_head_later_is_read_whole() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;
  let body = r#"{"request":"pause"}"#;

  let mut stream = TcpStream::connect(&address)?;
  stream.set_read_timeout(Some(PATIENCE))?;
  stream.write_all(
    format!(
      "POST /api/runs/x/control HTTP/1.1\r\nHost: {address}\r\nOrigin: http://{address}\r\n\
       X-The-Control: {}\r\nContent-Length: {}\r\n\r\n",
      dashboard.control_token(),
      body.len()
    )
    .as_bytes(),
  )?;
  std::thread::sleep(Duration::from_millis(200));

  // The body in two pieces, the head long read.
  let (start, end) = body.split_at(5);
  stream.write_all(start.as_bytes())?;
  std::thread::sleep(Duration::from_millis(100));
  stream.write_all(end.as_bytes())?;

  let reply = next_reply(&mut stream, &mut Vec::new())?;
  assert_eq!(
    reply.status,
    404,
    "the body read whole, the run then unknown: {}",
    reply.text()
  );

  dashboard.stop()?;

  Ok(())
}

/// A workspace of one experiment on one built dataset, as the host would read it.
struct Demo;

impl the_dash::ops::Workspace for Demo {
  fn catalogue(&self, _: &Store) -> Result<the_dash::ops::Catalogue, the_dash::ops::HostError> {
    let names = |texts: &[&str]| texts.iter().map(|text| text.parse()).collect::<Result<Vec<_>, _>>();

    Ok(the_dash::ops::Catalogue {
      experiments: vec![the_dash::ops::Experiment {
        name: "demo".parse()?,
        arms: names(&["base"])?,
        datasets: names(&["demo"])?,
        protocols: names(&["loso"])?,
        seeds: vec![1, 2],
      }],
      datasets: vec![the_dash::ops::Dataset {
        id: "demo".parse()?,
        built: true,
        subjects: names(&["S1", "S2"])?,
      }],
    })
  }
}

#[test]
fn the_launch_options_offer_the_workspace_and_defaults_with_reasons() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let options = DashOptions {
    workspace: Some(Arc::new(Demo)),
    ..options()
  };
  let (dashboard, address) = serve(&store, &options)?;

  let reply = get(&address, "/api/ops/options")?;
  let answer = reply.json()?;

  assert_eq!(reply.status, 200, "{answer}");
  assert_eq!(answer["experiments"][0]["arms"], serde_json::json!(["base"]));
  assert_eq!(answer["datasets"][0]["subjects"], serde_json::json!(["S1", "S2"]));
  assert_eq!(answer["workspace"]["remote"]["configured"], false);
  assert_eq!(
    answer["models"],
    serde_json::Value::Null,
    "the models are `/api/models`'s"
  );
  assert_eq!(answer["host"], serde_json::json!({ "os": std::env::consts::OS }));
  assert!(
    answer["devices"]
      .as_array()
      .is_some_and(|devices| devices.iter().any(|device| device["recommended"] == true))
  );
  assert!(answer["defaults"]["why"].as_array().is_some_and(|why| !why.is_empty()));
  assert_eq!(answer["defaults"]["feed"], "auto");
  assert!(
    answer["defaults"]["devices"]
      .as_array()
      .is_some_and(|devices| !devices.is_empty()),
    "a matrix has a device to run on"
  );
  assert!(answer["defaults"].get("workers").is_none(), "the devices say how many");
  assert_eq!(answer["limits"]["other"], the_dash::ops::JOBS);
  assert_eq!(answer["errors"], serde_json::json!([]));

  let some = get(&address, "/api/ops/options?parts=workspace,datasets")?.json()?;
  let keys: Vec<&String> = some.as_object().map_or_else(Vec::new, |object| object.keys().collect());
  assert_eq!(
    keys,
    ["datasets", "errors", "workspace"],
    "only the parts asked for: {some}"
  );
  assert_eq!(get(&address, "/api/ops/options?parts=everything")?.status, 400);

  let models = get(&address, "/api/models")?.json()?;
  assert!(
    models["recommended"]["why"]
      .as_str()
      .is_some_and(|why| why.contains("text encoder")),
    "the encoder this machine should use, with why: {models}"
  );

  dashboard.stop()?;

  Ok(())
}

#[test]
fn a_job_post_names_a_verb_the_server_knows_and_other_methods_are_405() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let (dashboard, address) = serve(&store, &options())?;
  let origin = format!("http://{address}");

  let unknown = support::post(
    &address,
    "/api/jobs/j1/delete",
    "",
    Some(&origin),
    Some(dashboard.control_token()),
  )?;
  let missing = support::post(
    &address,
    "/api/jobs/j1/pause",
    "",
    Some(&origin),
    Some(dashboard.control_token()),
  )?;
  let put = exchange(
    &address,
    format!("PUT /api/jobs HTTP/1.1\r\nHost: {address}\r\n\r\n").as_bytes(),
  )?;

  assert_eq!(unknown.status, 404, "{}", unknown.text());
  assert_eq!(missing.status, 404, "no such job: {}", missing.text());
  assert_eq!(put.status, 405);
  assert_eq!(put.header("allow"), Some("GET, HEAD, POST"));

  dashboard.stop()?;

  Ok(())
}
