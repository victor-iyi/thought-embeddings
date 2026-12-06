//! The jobs rows: a job's output on its way to every open event stream and back to a reader of its log, and the launch
//! forms' options and command preview over a workspace read from its files.

use std::collections::HashSet;
use std::io::Read;
use std::net::TcpStream;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use the::dash::http::{DashOptions, serve};
use the::ingest::testing::Demo;
use the::ingest::{Options, build};
use the::store::{Cancel, Store};

use super::client::{get, post, request};
use super::{host, options};
use crate::error::{BenchError, check};
use crate::suite::Suite;

/// Bytes of output the job of `dash/jobs/log-path` prints.
const JOB_BYTES: u64 = 4 << 20;

/// The same in a quick run.
const QUICK_JOB_BYTES: u64 = 256 << 10;

/// Event streams open while that job runs.
const LISTENERS: usize = 8;

/// The output a job keeps and a reader gets back, the newest: the server's ring.
const RING: u64 = 256 << 10;

/// How long a job may take to end before the row fails.
const JOB_PATIENCE: Duration = Duration::from_secs(60);

/// How often the row looks whether every stream saw its job end: a look at memory, not a request.
const JOB_POLL: Duration = Duration::from_millis(1);

/// The most bytes a listener holds of an event it has not read to its end.
const EVENT_BYTES: usize = 1 << 20;

/// Subjects of the built dataset behind `dash/ops/options` and `dash/ops/command`.
const SUBJECTS: usize = 24;

/// The demo catalogue the training crate's tests read, with its two recipes.
const CATALOGUE: [(&str, &str); 3] = [
  (
    "catalog.toml",
    include_str!("../../../../the-train/tests/fixtures/demo/catalog.toml"),
  ),
  (
    "recipes/demo.toml",
    include_str!("../../../../the-train/tests/fixtures/demo/recipes/demo.toml"),
  ),
  (
    "recipes/demo-trials.toml",
    include_str!("../../../../the-train/tests/fixtures/demo/recipes/demo-trials.toml"),
  ),
];

/// The action `dash/ops/command` previews: a matrix over two folds, checked against the catalogue.
const MATRIX: &str =
  r#"{"kind":"train_matrix","experiment":"demo","dataset":"demo","folds":["S01","S02"],"seeds":[1]}"#;

/// The benchmarks `dash/jobs/log-path`, `dash/ops/options` and `dash/ops/command`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a server cannot start, a job does not run to its end or a request fails.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  log_path(suite)?;
  ops_options(suite)?;

  ops_command(suite)
}

/// A stand-in for the `the` binary that prints `bytes` bytes of lines and exits 0, written into `dir`.
///
/// # Errors
///
/// [`BenchError::Io`] when it cannot be written.
fn printer(dir: &Path, bytes: u64) -> Result<std::path::PathBuf, BenchError> {
  let path = dir.join("the");
  let script = format!("#!/bin/sh\nyes 'a line of output from a job of the dashboard' | head -c {bytes}\n");
  let failed = |source| BenchError::Io {
    path: path.clone(),
    source,
  };

  std::fs::write(&path, script).map_err(failed)?;

  #[cfg(unix)]
  {
    use std::os::unix::fs::PermissionsExt as _;

    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).map_err(failed)?;
  }

  Ok(path)
}

/// One open event stream, read on a thread of its own: it counts every byte it receives and keeps the ids of the jobs
/// it saw end.
struct Listener {
  /// The thread that reads it, to its end.
  thread: std::thread::JoinHandle<()>,
  /// The jobs it saw end.
  ended: Arc<Mutex<HashSet<String>>>,
}

impl Listener {
  /// Opens a stream that carries no run and adds what it receives to `received`.
  ///
  /// # Errors
  ///
  /// [`BenchError::Io`] when the stream cannot be opened.
  fn open(address: &str, received: &Arc<AtomicU64>) -> Result<Self, BenchError> {
    use std::io::Write as _;

    let mut stream = TcpStream::connect(address).map_err(super::client::io(address))?;
    stream
      .write_all(request(address, "/api/stream?runs=").as_bytes())
      .map_err(super::client::io(address))?;

    let ended = Arc::new(Mutex::new(HashSet::new()));
    let (seen, received) = (Arc::clone(&ended), Arc::clone(received));
    let thread = std::thread::spawn(move || {
      let mut chunk = [0_u8; 16 << 10];
      let mut pending = Vec::new();

      while let Ok(read @ 1..) = stream.read(&mut chunk) {
        received.fetch_add(read as u64, Ordering::SeqCst);
        pending.extend_from_slice(&chunk[..read]);

        // Each whole event is read for the jobs it says ended; the rest waits for its end.
        while let Some(at) = pending.windows(2).position(|pair| pair == b"\n\n") {
          note_ended(&pending[..at], &seen);
          pending.drain(..at + 2);
        }

        if pending.len() > EVENT_BYTES {
          pending.clear();
        }
      }
    });

    Ok(Self { thread, ended })
  }

  /// Whether this stream saw job `id` end.
  fn saw_end(&self, id: &str) -> bool {
    self.ended.lock().is_ok_and(|ended| ended.contains(id))
  }
}

/// Adds to `ended` every job a `jobs` event says has ended.
fn note_ended(event: &[u8], ended: &Mutex<HashSet<String>>) {
  let text = String::from_utf8_lossy(event);

  if !text.lines().any(|line| line == "event: jobs") {
    return;
  }

  let Some(data) = text.lines().find_map(|line| line.strip_prefix("data: ")) else {
    return;
  };
  let Ok(message) = serde_json::from_str::<serde_json::Value>(data) else {
    return;
  };
  let finished = message["jobs"]
    .as_array()
    .into_iter()
    .flatten()
    .filter(|job| matches!(job["state"].as_str(), Some("succeeded" | "failed" | "cancelled")));

  if let Ok(mut ended) = ended.lock() {
    ended.extend(finished.filter_map(|job| job["id"].as_str().map(str::to_owned)));
  }
}

/// `dash/jobs/log-path`: a job that prints [`JOB_BYTES`] runs while [`LISTENERS`] event streams listen; the row waits
/// until every stream saw it end, then reads its log back whole. Its count is the bytes the streams received in all:
/// what a job's output costs every open page, though none shows its log.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the server cannot start, the job fails or its log cannot be read.
fn log_path(suite: &mut Suite) -> Result<(), BenchError> {
  let bytes = suite.sized(JOB_BYTES, QUICK_JOB_BYTES);

  suite.bench("dash/jobs/log-path", |b| {
    let store = b.scratch_store()?;
    let bin = b.scratch_dir()?;
    let options = DashOptions {
      control: true,
      exe: Some(printer(bin.path(), bytes)?),
      ..options()
    };
    let dashboard = serve(&store, host(), &options).map_err(BenchError::other)?;
    let (address, token) = (dashboard.address().to_string(), dashboard.control_token().to_owned());

    let received = Arc::new(AtomicU64::new(0));
    let listeners = (0..LISTENERS)
      .map(|_| Listener::open(&address, &received))
      .collect::<Result<Vec<_>, _>>()?;

    {
      let received = Arc::clone(&received);
      b.ops("bytes the streams received", move || received.load(Ordering::SeqCst));
    }

    b.throughput_bytes(bytes);

    let measured = b.try_iter(|| {
      let job = post(&address, "/api/jobs", r#"{"action": {"kind": "store_status"}}"#, &token)?;
      check(job.status == 202, "the job is admitted")?;

      let id = json(&job.body)?["job"]["id"].as_str().unwrap_or_default().to_owned();
      let patience = Instant::now() + JOB_PATIENCE;

      while !listeners.iter().all(|listener| listener.saw_end(&id)) {
        check(Instant::now() < patience, "every stream sees the job end in time")?;
        std::thread::sleep(JOB_POLL);
      }

      check(
        json(&get(&address, &format!("/api/jobs/{id}"))?.body)?["job"]["state"] == "succeeded",
        "the job runs to its end",
      )?;

      // A finished job's log stands still: read on until a read brings nothing new.
      let (mut from, mut read) = (0, 0);

      loop {
        let log = json(&get(&address, &format!("/api/jobs/{id}/log?from={from}"))?.body)?;
        let to = log["to"].as_u64().unwrap_or(from);
        read += log["text"].as_str().map_or(0, str::len) as u64;

        if to == from {
          break;
        }

        from = to;
      }

      check(
        read == bytes.min(RING),
        "the log reads back the newest of the output, whole",
      )?;

      Ok(read)
    });

    dashboard.stop().map_err(BenchError::other)?;

    for listener in listeners {
      let _ = listener.thread.join();
    }

    measured
  })
}

/// `body` as JSON.
///
/// # Errors
///
/// [`BenchError::Check`] when it is not JSON.
fn json(body: &[u8]) -> Result<serde_json::Value, BenchError> {
  serde_json::from_slice(body).map_err(|error| BenchError::Check(format!("the answer is JSON: {error}")))
}

/// A workspace in `dir` as a person's is: the demo catalogue in `experiments/`, and a store under `res/store` that
/// holds the demo dataset built from [`SUBJECTS`] subjects; the store, opened.
///
/// # Errors
///
/// [`BenchError::Io`] when a file cannot be written, [`BenchError::Other`] when the dataset does not build.
fn workspace(dir: &Path) -> Result<Store, BenchError> {
  let io = |path: &Path| {
    let path = path.to_path_buf();

    move |source| BenchError::Io { path, source }
  };
  let experiments = dir.join("experiments");
  std::fs::create_dir_all(experiments.join("recipes")).map_err(io(&experiments))?;

  for (name, text) in CATALOGUE {
    let path = experiments.join(name);
    std::fs::write(&path, text).map_err(io(&path))?;
  }

  let source = dir.join("source");
  std::fs::create_dir_all(&source).map_err(io(&source))?;

  for subject in 0..SUBJECTS {
    let path = source.join(format!("S{subject:02}.csv"));
    let text = format!("Subject {subject} reads.;1 2 3 4\nSubject {subject} reads again.;5 6 7\n");
    std::fs::write(&path, text).map_err(io(&path))?;
  }

  let store = Store::open(dir.join("res").join("store")).map_err(BenchError::other)?;
  build(&store, &Demo::default(), &source, &Options::new(Cancel::new())).map_err(BenchError::other)?;

  Ok(store)
}

/// A dashboard over [`workspace`]'s store with the workspace reader the `the` binary hands it, and its address.
///
/// # Errors
///
/// As [`workspace`], and [`BenchError::Other`] when the server cannot start.
fn workspace_server(dir: &Path) -> Result<(the::dash::http::Dashboard, String), BenchError> {
  let store = workspace(dir)?;
  let options = DashOptions {
    workspace: Some(Arc::new(the::workspace::Host)),
    ..options()
  };
  let dashboard = serve(&store, host(), &options).map_err(BenchError::other)?;
  let address = dashboard.address().to_string();

  Ok((dashboard, address))
}

/// `dash/ops/options`: `GET /api/ops/options`, every part, over [`workspace`]: the catalogue file read and resolved,
/// the dataset registry and each dataset's pinned index read. Time only.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the workspace does not build, the server cannot start or the request fails.
fn ops_options(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("dash/ops/options", |b| {
    let dir = b.scratch_dir()?;
    let (dashboard, address) = workspace_server(dir.path())?;

    let measured = b.try_iter(|| {
      let reply = get(&address, "/api/ops/options")?;
      check(reply.status == 200, "the options are served")?;

      let options = json(&reply.body)?;
      let built = options["datasets"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|dataset| dataset["id"] == Demo::ID);
      check(
        built.is_some_and(|dataset| dataset["subjects"].as_array().map(Vec::len) == Some(SUBJECTS)),
        "the built dataset is offered with every subject",
      )?;

      Ok(reply.body.len())
    });

    dashboard.stop().map_err(BenchError::other)?;

    measured
  })
}

/// `dash/ops/command`: `GET /api/ops/command` for a matrix over two folds, as the Train form previews it, over
/// [`workspace`]: the action checked against the catalogue and the built dataset, then its command built. Time only.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the workspace does not build, the server cannot start or the request fails.
fn ops_command(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("dash/ops/command", |b| {
    let dir = b.scratch_dir()?;
    let (dashboard, address) = workspace_server(dir.path())?;
    let path = format!("/api/ops/command?action={}", super::client::encode(MATRIX));

    let measured = b.try_iter(|| {
      let reply = get(&address, &path)?;
      check(reply.status == 200, "the command is served")?;
      check(
        json(&reply.body)?["argv"]
          .as_array()
          .is_some_and(|argv| argv.iter().any(|arg| arg == "--folds=S01,S02")),
        "the command names the folds",
      )?;

      Ok(reply.body.len())
    });

    dashboard.stop().map_err(BenchError::other)?;

    measured
  })
}
