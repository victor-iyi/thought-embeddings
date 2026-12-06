//! The one HTTP client: a token kept from another host, one connection and one name lookup for many calls, a range
//! a host ignored, the futures it makes, and the proxy the environment names.

use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_adapter::{IngestError, RemoteFile};
use the_store::Cancel;

use super::{BODY, FAST, Reply, TestResult, honest, in_child, serve};
use crate::fetch::FetchOptions;
use crate::fetch::files::fetch_files_with;
use crate::net::{Client, Proxies, Ranged, build, client_on};
use crate::testing::Server;

/// Runs `work` on the runtime and waits for it on this thread.
fn on<T: Send + 'static>(
  work: impl Future<Output = Result<T, IngestError>> + Send + 'static,
) -> Result<T, IngestError> {
  the_io::block_on(work, &Cancel::new()).map_err(|error| crate::net::from_io(error, "the test".as_ref()))?
}

/// Proxy settings no test environment holds: only one variable set, to `proxy`.
fn settings(proxy: &str) -> Proxies {
  let mut proxies: Proxies = Default::default();
  proxies[2] = Some(proxy.into());

  proxies
}

#[test]
fn proxy_settings_switched_back_and_forth_keep_one_client_each() {
  let pid = std::process::id();
  let (first, second) = (
    settings("http://127.0.0.1:9/first"),
    settings("http://127.0.0.1:9/second"),
  );

  let built = Client::shared_under(pid, first.clone());

  for _ in 0..10 {
    let _ = Client::shared_under(pid, second.clone());
    assert!(
      std::ptr::eq(Client::shared_under(pid, first.clone()), built),
      "the same client again"
    );
  }

  assert_eq!(Client::kept_under(&first), 1);
  assert_eq!(Client::kept_under(&second), 1);
}

#[test]
fn a_cross_host_redirect_drops_the_token() -> TestResult {
  let (target, landed) = serve(|_, _| Reply::ok(BODY));

  // The same server by another name: `localhost`, where the token went to `127.0.0.1`.
  let elsewhere = target.replace("127.0.0.1", "localhost");

  let (address, first) = serve(move |_, _| Reply {
    headers: vec![("location", format!("{elsewhere}/landed"))],
    ..Reply::status(302)
  });

  let client = Client::shared().with_header(Some(("authorization".to_owned(), "Bearer token".to_owned())));
  let url = format!("{address}/start");
  let body = on({
    let client = client.clone();
    async move { client.get_bytes(&url, 64, &Cancel::new()).await }
  })?;

  assert_eq!(&body[..], BODY);
  assert_eq!(first.header("authorization"), [Some("Bearer token".to_owned())]);
  assert_eq!(
    landed.header("authorization"),
    [None],
    "the token stays with the host it was sent to"
  );

  Ok(())
}

#[test]
fn one_client_reuses_one_connection_for_3_plus_h_calls() -> TestResult {
  let server = Server::start(|request, _| match request.path.as_str() {
    "/a" | "/b" => Reply::ok(r#"{"ok": true}"#),
    _ => Reply::file(BODY, request.range),
  })?;

  server.set_keep_alive(true);

  let address = server.address().to_owned();
  let client = Client::shared();

  for page in ["a", "b"] {
    let url = format!("{address}/{page}");
    let value: serde_json::Value = on({
      let client = client.clone();
      async move { client.get_json(&url, 64, &Cancel::new()).await }
    })?;

    assert_eq!(value["ok"], true);
  }

  let dest = tempfile::tempdir()?;

  let file = RemoteFile {
    path: "file.csv".to_owned(),
    url: format!("{address}/file.csv"),
    bytes: Some(BODY.len() as u64),
    sha256: None,
  };

  fetch_files_with(&[file], dest.path(), &FetchOptions::default(), &Cancel::new(), &FAST)?;

  // The H headers of a model's weight files: a range read each. This host sends from the first byte asked for to the
  // end of the file.
  for _ in 0..4 {
    let url = format!("{address}/weights");
    let got = on({
      let client = client.clone();
      async move { client.get_range(&url, 0..8, 64, &Cancel::new()).await }
    })?;

    assert_eq!((&got.bytes[..], got.start), (BODY, 0));
  }

  let counts = server.counts();

  assert_eq!(counts.requests, 7);
  assert_eq!(counts.connections, 1, "every call went over the first connection");

  Ok(())
}

/// A name lookup that counts its calls and knows one name, `localhost`.
struct Counting(Arc<AtomicUsize>);

impl reqwest::dns::Resolve for Counting {
  fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
    self.0.fetch_add(1, Ordering::SeqCst);

    let known = name.as_str() == "localhost";

    Box::pin(async move {
      if !known {
        return Err("an unknown name".into());
      }

      let addresses: reqwest::dns::Addrs = Box::new(std::iter::once(SocketAddr::from(([127, 0, 0, 1], 0))));

      Ok(addresses)
    })
  }
}

#[test]
fn a_name_is_resolved_once_per_connection() -> TestResult {
  let lookups = Arc::new(AtomicUsize::new(0));
  let client = client_on(build(Some(Arc::new(Counting(Arc::clone(&lookups)))))?);

  let server = Server::start(honest)?;
  server.set_keep_alive(true);

  let address = server.address().replace("127.0.0.1", "localhost");

  for _ in 0..3 {
    let url = format!("{address}/file.csv");
    let body = on({
      let client = client.clone();
      async move { client.get_bytes(&url, 64, &Cancel::new()).await }
    })?;

    assert_eq!(&body[..], BODY);
  }

  assert_eq!(server.counts().connections, 1);
  assert_eq!(lookups.load(Ordering::SeqCst), 1, "one lookup for the one connection");

  Ok(())
}

#[test]
fn a_range_answered_200_keeps_the_first_cap_bytes() -> TestResult {
  let (ignoring, _ignoring) = serve(|_, _| Reply::ok(BODY));
  let (resuming, _resuming) = serve(honest);
  let client = Client::shared();

  let url = format!("{ignoring}/file.csv");
  let whole = on({
    let client = client.clone();
    async move { client.get_range(&url, 5..10, 8, &Cancel::new()).await }
  })?;

  assert_eq!(
    whole,
    Ranged {
      bytes: BODY[..8].to_vec().into(),
      start: 0,
      total: Some(20),
    }
  );

  // An honest host answers `206` from the byte asked for (this one, to the end of the file).
  let url = format!("{resuming}/file.csv");
  let part = on({
    let client = client.clone();
    async move { client.get_range(&url, 5..10, 64, &Cancel::new()).await }
  })?;

  assert_eq!((&part.bytes[..], part.start, part.total), (&BODY[5..], 5, Some(20)));

  // A body over the cap is refused when the host sent what was asked: here, all of it.
  let url = format!("{ignoring}/file.csv");
  let refused = on({
    let client = client.clone();
    async move { client.get_bytes(&url, 8, &Cancel::new()).await }
  });

  assert!(
    matches!(&refused, Err(IngestError::Fetch { reason, .. }) if reason.contains("larger than 8 bytes")),
    "{refused:?}"
  );

  Ok(())
}

/// Asks the compiler whether a value is `Send`.
fn send<T: Send>(_: &T) {}

#[test]
fn client_futures_are_send() {
  let (client, cancel) = (Client::shared(), Cancel::new());

  send(&client.get_bytes("http://127.0.0.1:9/x", 1, &cancel));
  send(&client.get_range("http://127.0.0.1:9/x", 0..1, 1, &cancel));
  send(&client.get_json::<serde_json::Value>("http://127.0.0.1:9/x", 1, &cancel));
}

/// Where the proxy test's child finds its proxy: the parent's server.
const PROXY: &str = "THE_INGEST_TEST_PROXY";

#[test]
fn the_client_goes_through_the_proxy_the_environment_names() -> TestResult {
  // The proxy is a server of the parent's, so the parent reads what it was asked once the child is done.
  let proxy = std::env::var(PROXY).ok();
  let parent = proxy
    .is_none()
    .then(|| Server::start(|_, _| Reply::status(404)))
    .transpose()?;
  let address = proxy.or_else(|| parent.as_ref().map(|server| server.address().to_owned()));

  let env = [
    ("HTTP_PROXY", address.as_deref()),
    ("HTTPS_PROXY", address.as_deref()),
    ("http_proxy", None),
    ("https_proxy", None),
    ("ALL_PROXY", None),
    ("all_proxy", None),
    ("NO_PROXY", None),
    ("no_proxy", None),
    (PROXY, address.as_deref()),
  ];

  in_child(
    module_path!(),
    "the_client_goes_through_the_proxy_the_environment_names",
    None,
    &env,
    || {
      // An `.invalid` name never resolves: only a proxy can answer it.
      let url = "http://files.example.invalid/x".to_owned();
      let got = on({
        let client = Client::shared().clone();
        async move { client.get_bytes(&url, 64, &Cancel::new()).await }
      });

      assert!(
        matches!(&got, Err(IngestError::Fetch { reason, .. }) if reason.contains("404")),
        "the proxy's answer came back: {got:?}"
      );

      Ok(())
    },
  )?;

  if let Some(server) = parent {
    let asked: Vec<String> = server.seen().into_iter().map(|seen| seen.path).collect();

    assert_eq!(asked.len(), 1, "{asked:?}");
    assert!(asked[0].contains("files.example.invalid"), "{asked:?}");
  }

  Ok(())
}
