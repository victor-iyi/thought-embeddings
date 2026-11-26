//! The fetch's tests, and what they share: a local server started with a handler, a toy adapter, a bench (a store
//! and a source folder), and a stream of bytes with its hashes.

mod checkpoints;
mod checks;
mod files;
mod fixture;
mod hashes;
mod listing;
mod lock;
mod net;
mod resume;
mod retry;
mod run;
mod state;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use the_adapter::{Adapter, IngestError, Job, Lowering, Remote, RemoteFile, Source, Unit};
use the_ir::{Access, DatasetCard, DatasetId, Modality, Paradigm};
use the_store::{Cancel, FileEntry, Key, Producer, Store, producer};
use tracing::Span;

use super::download::Fetcher;
use super::lock::Writes;
use super::partial::partial_path;
use super::retry::Retry;
use super::state::state_path;
use super::{FetchedFile, agent, wait_for};
use crate::test_support::TestResult;
use crate::testing::{Reply, Seen, Server, sha256};

/// Retries fast: three attempts, a millisecond's pause. A silent host is waited for as long as a loaded machine may
/// take to answer, and no attempt at a 20-byte file counts as progress.
const FAST: Retry = Retry {
  attempts: 3,
  base: Duration::from_millis(1),
  stall: Duration::from_secs(30),
  progress: 1 << 20,
  patience: Duration::from_secs(30),
};

/// The bytes every test file holds: 20 of them.
const BODY: &[u8] = b"0123456789abcdefghij";

/// The variable that tells a re-run test binary which test it runs as a child.
const CHILD: &str = "THE_INGEST_FETCH_CHILD";

/// Runs `body` in a child process of this test binary: the test `name` of `module` (`module_path!()`), alone.
///
/// The child runs with `THE_NO_DOTENV=1`, without `THE_DOWNLOADS`, at `workers` runtime workers (the default for
/// `None`), and with `env` set (`Some`) or removed (`None`). The runtime and the process's permits are made once per
/// process, so a test that needs its own counts them in a process of its own. In the child, `body` runs.
fn in_child(
  module: &str,
  name: &str,
  workers: Option<usize>,
  env: &[(&str, Option<&str>)],
  body: impl FnOnce() -> TestResult,
) -> TestResult {
  let test = format!("{}::{name}", module.split_once("::").map_or(module, |(_, rest)| rest));

  if std::env::var(CHILD).is_ok_and(|child| child == test) {
    return body();
  }

  let mut command = std::process::Command::new(std::env::current_exe()?);

  command
    .args([test.as_str(), "--exact", "--test-threads", "1", "--nocapture"])
    .env(CHILD, &test)
    .env("THE_NO_DOTENV", "1")
    .env_remove("THE_DOWNLOADS");

  match workers {
    Some(workers) => command.env("THE_IO_WORKERS", workers.to_string()),
    None => command.env_remove("THE_IO_WORKERS"),
  };

  for (name, value) in env {
    match value {
      Some(value) => command.env(name, value),
      None => command.env_remove(name),
    };
  }

  let output = command.output()?;
  let (out, err) = (
    String::from_utf8_lossy(&output.stdout),
    String::from_utf8_lossy(&output.stderr),
  );

  if !output.status.success() || !out.contains("1 passed") {
    return Err(format!("{test} failed in its child process:\n{out}\n{err}").into());
  }

  Ok(())
}

/// Starts a local server that answers with `handler(request, nth request)`; returns its address beside it.
fn serve(handler: impl Fn(&Seen, usize) -> Reply + Send + Sync + 'static) -> (String, Server) {
  serve_at(|_| handler)
}

/// As [`serve`], with the handler made from the server's own address (for replies that link back to it).
fn serve_at<H>(make: impl FnOnce(String) -> H) -> (String, Server)
where
  H: Fn(&Seen, usize) -> Reply + Send + Sync + 'static,
{
  let server = Server::start_at(make).expect("a local port");

  (server.address().to_owned(), server)
}

/// A host that answers every request for `BODY` honestly: all of it, or the rest from the byte asked for.
fn honest(request: &Seen, _: usize) -> Reply {
  Reply::file(BODY, request.range)
}

/// `length` bytes with no period a block of a download could share.
fn stream(length: usize) -> Vec<u8> {
  (0..length)
    .map(|i| u8::try_from((i * 31 + i / 1024) % 251).unwrap_or(0))
    .collect()
}

/// What hashing `data` in one go gives: its BLAKE3, and its SHA-256 in hexadecimal.
fn direct(data: &[u8]) -> (Key, String) {
  (Key::from(blake3::hash(data)), sha256(data))
}

/// A dataset that reads `.csv` files from wherever they are published, and lists no folder named `skip`.
struct Toy {
  /// What it publishes.
  remote: Option<Remote>,
}

impl Adapter for Toy {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static("toy") }
  }

  fn card(&self) -> DatasetCard {
    DatasetCard {
      id: DatasetId::from_static("toy"),
      name: "Toy".to_owned(),
      version: "1".to_owned(),
      modality: Modality::Eeg,
      paradigm: Paradigm::NaturalReading,
      languages: vec![],
      citation: String::new(),
      doi: None,
      license: "CC0".to_owned(),
      access: Access::Open,
      url: String::new(),
      preprocessing: vec![],
      adapter: "toy".to_owned(),
      adapter_version: 1,
    }
  }

  fn remote(&self) -> Option<Remote> {
    self.remote.clone()
  }

  fn place(&self, remote_path: &str) -> Option<String> {
    remote_path
      .strip_suffix(".csv")
      .map(|_| remote_path.trim_start_matches('/').to_owned())
  }

  fn descend(&self, remote_folder: &str) -> bool {
    !remote_folder.contains("skip")
  }

  fn expected(&self) -> &'static str {
    "*.csv"
  }

  fn discover(&self, _: &Path) -> Result<Vec<Unit>, IngestError> {
    Ok(Vec::new())
  }

  fn lowering(&self) -> Producer {
    producer!("test/toy", 1)
  }

  fn lower(&self, _: &Lowering<'_>, _: &mut [Source], _: &Path, _: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
    Ok(Vec::new())
  }
}

/// `BODY` published at `<address>/file.csv`, with its size and checksum if `described`.
fn published(address: &str, described: bool) -> RemoteFile {
  RemoteFile {
    path: "file.csv".to_owned(),
    url: format!("{address}/file.csv"),
    bytes: described.then_some(BODY.len() as u64),
    sha256: described.then(|| sha256(BODY)),
  }
}

/// A store and a source folder in a fresh temporary directory.
struct Bench {
  /// Holds both.
  work: tempfile::TempDir,
  /// The store.
  store: Store,
  /// Checked by every fetch of this bench.
  cancel: Cancel,
  /// What the fetches of this bench credited to the whole fetch's progress bar.
  credited: Arc<AtomicU64>,
  /// The bytes the fetches of this bench received from their hosts.
  transferred: Arc<AtomicU64>,
}

impl Bench {
  /// A fresh bench.
  fn new() -> Result<Self, Box<dyn std::error::Error>> {
    let work = tempfile::tempdir()?;
    let store = Store::open(work.path().join("store"))?;
    fs::create_dir_all(work.path().join("src"))?;

    Ok(Self {
      work,
      store,
      cancel: Cancel::new(),
      credited: Arc::new(AtomicU64::new(0)),
      transferred: Arc::new(AtomicU64::new(0)),
    })
  }

  /// The source folder.
  fn root(&self) -> PathBuf {
    self.work.path().join("src")
  }

  /// Fetches one file with `retry`.
  fn fetch_file(&self, file: &RemoteFile, retry: &Retry) -> Result<FetchedFile, IngestError> {
    self.fetch_file_until(file, retry, &self.cancel)
  }

  /// Fetches one file with `retry`, stopped by `cancel` rather than the bench's own flag.
  ///
  /// It blocks as the public forms do: on the runtime, and until the download's writes have ended.
  fn fetch_file_until(&self, file: &RemoteFile, retry: &Retry, cancel: &Cancel) -> Result<FetchedFile, IngestError> {
    let writes = Writes::default();
    let fetcher = self.fetcher(retry, cancel, &writes);
    let file = file.clone();

    wait_for(
      async move { fetcher.fetch_file(&file).await },
      cancel,
      &self.root(),
      "the bench",
      &writes,
    )
  }

  /// A fetcher of one file into this bench, with `retry`, stopped by `cancel`, its writes counted in `writes`.
  fn fetcher(&self, retry: &Retry, cancel: &Cancel, writes: &Writes) -> Fetcher {
    Fetcher {
      store: Some(self.store.clone()),
      client: agent(retry.stall),
      root: self.root(),
      cancel: cancel.clone(),
      retry: *retry,
      overall: Span::none(),
      credited: Arc::clone(&self.credited),
      transferred: Arc::clone(&self.transferred),
      writes: writes.clone(),
    }
  }

  /// The fetched file's bytes.
  fn read(&self) -> std::io::Result<Vec<u8>> {
    fs::read(self.root().join("file.csv"))
  }

  /// Whether a partial file, or the hashes saved beside one, is left.
  fn partial_left(&self) -> bool {
    let partial = partial_path(&self.root().join("file.csv"));

    partial.exists() || state_path(&partial).exists()
  }

  /// The bytes the fetches of this bench credited to the progress bar.
  fn credited(&self) -> u64 {
    self.credited.load(Ordering::Relaxed)
  }

  /// The bytes the fetches of this bench received from their hosts.
  fn transferred(&self) -> u64 {
    self.transferred.load(Ordering::Relaxed)
  }
}
