//! The request parser never panics, the limits hold, an unknown path is 404, the request checks refuse what they must,
//! off loopback a token is required, and no response carries an `Access-Control-Allow-*` header.

mod support;

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use proptest::prelude::*;
use support::{Checked, exchange, get, options, serve};
use the_dash::http::request::{HEAD_LIMIT, decode, parse_head, read_request};
use the_dash::http::{Limits, TOKEN_PARAM};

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
