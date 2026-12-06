//! The client rows: what one shared client costs in connections and in name lookups.

use the::ingest::net::Client;
use the::ingest::testing::{Reply, Server};
use the::ingest::{FetchOptions, RemoteFile, fetch_files};
use the::store::Cancel;

use super::rig::Last;
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Range reads of one iteration of `net/connects`: the H weight headers of a pin.
const HEADERS: usize = 4;

/// Calls of one iteration of `net/dns-lookups`.
const NAMED_CALLS: usize = 8;

/// The client rows.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a call fails or a count is not the one a row must measure.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  connects(suite)?;
  lookups(suite)
}

/// Runs `work` on the runtime from this thread.
fn on<T: Send + 'static>(
  work: impl Future<Output = Result<T, the::ingest::IngestError>> + Send + 'static,
) -> Result<T, BenchError> {
  Ok(the::io::block_on(work, &Cancel::new()).map_err(BenchError::other)??)
}

/// A keep-alive host of two JSON pages and a 20-byte file.
fn host() -> Result<Server, BenchError> {
  let server = Server::start(|request, _| match request.path.as_str() {
    "/a" | "/b" => Reply::ok(r#"{"ok": true}"#),
    _ => Reply::file(b"0123456789abcdefghij", request.range),
  })
  .map_err(BenchError::other)?;

  server.set_keep_alive(true);
  server.set_log(false);

  Ok(server)
}

/// `net/connects`: the `3 + H` calls of a pin (two JSON pages, one file, H range reads) on the shared client.
fn connects(suite: &mut Suite) -> Result<(), BenchError> {
  let mut note = None;

  suite.bench("net/connects", |b| {
    let server = host()?;
    let address = server.address().to_owned();
    let last = Last::default();
    let scratch = b.scratch();

    // Counted runs come after the warm-up, which opened the one connection: each counts 0 new ones.
    b.ops(
      "new connections after warm-up",
      last.reader(server.clone(), |counts| counts.connections),
    );

    let measured = b.try_iter_with_setup(
      || scratch.dir(),
      |dest| {
        for page in ["a", "b"] {
          let url = format!("{address}/{page}");
          on(async move {
            Client::shared()
              .get_json::<serde_json::Value>(&url, 64, &Cancel::new())
              .await
          })?;
        }

        let file = RemoteFile {
          path: "file.csv".to_owned(),
          url: format!("{address}/file.csv"),
          bytes: Some(20),
          sha256: None,
        };

        fetch_files(&[file], dest.path(), &FetchOptions::default(), &Cancel::new())?;

        for _ in 0..HEADERS {
          let url = format!("{address}/weights");
          on(async move { Client::shared().get_range(&url, 0..8, 64, &Cancel::new()).await })?;
        }

        Ok(dest)
      },
    );

    check(
      server.counts().connections == 1,
      "every call of every run shares one connection",
    )?;
    note = Some(last.line("net/connects"));

    measured
  })?;

  if let Some(note) = note {
    suite.note(note);
  }

  Ok(())
}

// A lookup is made per new connection, never per request (the-ingest's test counts them with a counting resolver,
// which is crate-private); through the public API the row counts the connections a `localhost` name opened, and the
// warm-up opened the one connection every counted run reuses.
/// `net/dns-lookups`: calls to a host named `localhost`, over the one pooled connection.
fn lookups(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("net/dns-lookups", |b| {
    let server = host()?;
    let address = server.address().replace("127.0.0.1", "localhost");
    let last = Last::default();

    b.ops(
      "new connections after warm-up",
      last.reader(server.clone(), |counts| counts.connections),
    );

    b.try_iter(|| {
      for _ in 0..NAMED_CALLS {
        let url = format!("{address}/file.csv");
        on(async move { Client::shared().get_bytes(&url, 64, &Cancel::new()).await })?;
      }

      Ok(())
    })
  })
}
