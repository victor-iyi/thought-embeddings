//! The rows that count what a first download and build cost when each file waits for the host:
//! `fetch-build/cold/serial`, and `fetch-build/cold/pipelined`, which builds each file as it lands.
//!
//! Each is a process benchmark: the whole of it runs in a child process of its own, whose CPU time, wall time and
//! largest resident size are reported. The host is the ingest crate's local test server, slowed by a pause for every
//! request; the dataset is its demo, a folder of small files.

use std::time::Duration;

use the::ingest::testing::{Demo, Server};
use the::ingest::{Options, build, fetch, fetch_and_build_blocking};
use the::store::Cancel;

use crate::error::{BenchError, check, io};
use crate::suite::Suite;

/// How long the host waits before it answers each request.
const REQUEST_DELAY: Duration = Duration::from_millis(20);

/// Files of the dataset the row downloads and builds.
const FILES: usize = 12;

/// The same in a quick run.
const QUICK_FILES: usize = 3;

/// The rows `fetch-build/cold/serial` and `fetch-build/cold/pipelined`.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the host cannot start, the download or the build fails, or the build does not make
/// every unit.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let files = suite.sized(FILES, QUICK_FILES);

  // The child runs the body alone: the host, the dataset and the store are made inside it.
  suite.bench_process("fetch-build/cold/serial", |b| {
    let bodies: Vec<(String, String)> = (0..files)
      .map(|index| {
        (
          format!("S{index:02}.csv"),
          format!("The cat sat {index}.;1 2 3 4\nA dog ran {index}.;5 6 7\n"),
        )
      })
      .collect();

    let server = Server::files(bodies.clone()).map_err(BenchError::other)?;
    server.set_log(false);

    server.set_delay(REQUEST_DELAY);

    let remote = bodies
      .iter()
      .map(|(name, body)| the::ingest::RemoteFile {
        path: name.clone(),
        url: format!("{}/{name}", server.address()),
        bytes: Some(body.len() as u64),
        sha256: Some(the::ingest::testing::sha256(body.as_bytes())),
      })
      .collect();

    let demo = Demo { remote: Some(remote) };
    let root = b.scratch_dir()?;
    let store = b.scratch_store()?;

    // One file and one unit at a time: the baseline for a change that overlaps them.
    let options = Options::new(Cancel::new()).with_jobs(Some(1)).with_downloads(Some(1));

    b.throughput_items(files as u64);

    b.try_iter(|| {
      let fetched = fetch(&store, &demo, root.path(), &options)?;
      let built = build(&store, &demo, root.path(), &options)?;

      check(fetched.files.len() == files, "every file is downloaded")?;
      check(
        built.units.len() == files && built.lowered() == files,
        "every unit is lowered",
      )?;

      std::fs::metadata(root.path()).map_err(io(root.path()))?;

      Ok((fetched, built))
    })
  })?;

  pipelined(suite)
}

/// The row `fetch-build/cold/pipelined`: the serial row's dataset and host, fetched and built side by side.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the host cannot start, the download or the build fails, or the build does not make
/// every unit.
fn pipelined(suite: &mut Suite) -> Result<(), BenchError> {
  let files = suite.sized(FILES, QUICK_FILES);

  // The child runs the body alone: the host, the dataset and the store are made inside it.
  suite.bench_process("fetch-build/cold/pipelined", |b| {
    let bodies: Vec<(String, String)> = (0..files)
      .map(|index| {
        (
          format!("S{index:02}.csv"),
          format!("The cat sat {index}.;1 2 3 4\nA dog ran {index}.;5 6 7\n"),
        )
      })
      .collect();

    let server = Server::files(bodies.clone()).map_err(BenchError::other)?;
    server.set_log(false);

    server.set_delay(REQUEST_DELAY);

    let remote = bodies
      .iter()
      .map(|(name, body)| the::ingest::RemoteFile {
        path: name.clone(),
        url: format!("{}/{name}", server.address()),
        bytes: Some(body.len() as u64),
        sha256: Some(the::ingest::testing::sha256(body.as_bytes())),
      })
      .collect();

    let demo = Demo { remote: Some(remote) };
    let root = b.scratch_dir()?;
    let store = b.scratch_store()?;

    // The serial row's limits, so the two rows differ only in the overlap: one file and one unit at a time.
    let options = Options::new(Cancel::new()).with_jobs(Some(1)).with_downloads(Some(1));

    b.throughput_items(files as u64);

    b.try_iter(|| {
      let (fetched, built) = fetch_and_build_blocking(&store, &demo, root.path(), &options)?;

      check(fetched.files.len() == files, "every file is downloaded")?;
      check(
        built.units.len() == files && built.lowered() == files,
        "every unit is lowered",
      )?;

      std::fs::metadata(root.path()).map_err(io(root.path()))?;

      Ok((fetched, built))
    })
  })
}
