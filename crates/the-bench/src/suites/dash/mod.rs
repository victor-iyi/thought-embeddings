//! The `dash` suite: what the dashboard's server costs for a page of a run, the live strip, a snapshot, a backfilled
//! stream, a burst of idle connections, a job's output on its way to the open streams and a reader, and the launch
//! forms' options and command.
//!
//! | Benchmarks | What one iteration does | The count |
//! |---|---|---|
//! | `dash/run-page/cold` | serves a finished run of 5,000 lines to a fresh server: the page's requests in order | read events |
//! | `dash/now/10-runs` | asks `GET /api/now` of a server over 10 runs, 3 of them live | read events |
//! | `dash/snapshot/8-runs` | writes a snapshot of 8 runs into a store that has none | read events |
//! | `dash/stream/backfill-5k` | opens the stream of a run of 5,000 lines and reads it to the last line | none: time |
//! | `dash/cheap/64-idle-sockets` | opens 64 connections that say nothing, then asks `GET /api/meta`, served | none: time |
//! | `dash/slow-client` | 100 `GET /api/meta` while one client sends a head a byte every 100 ms | requests refused |
//! | `dash/jobs/log-path` | runs a job that prints 4 MiB until 8 open streams see it end, then reads its log | bytes streamed |
//! | `dash/ops/options` | asks `GET /api/ops/options` over a workspace's catalogue and a built dataset | none: time |
//! | `dash/ops/command` | asks `GET /api/ops/command` for a two-fold matrix over that workspace | none: time |
//! | `dash/signals/wave` | reads 10 s of 105 channels at 500 Hz into 1,200 columns of min and max | bytes sent |
//! | `dash/signals/spectrogram` | reads one channel's 60 s as a spectrogram (`nfft` 256) in 1,200 columns | bytes sent |
//! | `dash/space/points` | reads a run's 20,000 projected test rows with their label codes | bytes sent |
//! | `dash/space/neighbours` | finds a row's 10 nearest of 20,000 test rows of 768 values by cosine | bytes sent |
//!
//! Every server listens on `127.0.0.1` and every client is a plain socket that sends its requests in the order the
//! page does. The runs are synthetic. A count of read events is the number of reads the store itself logs under the
//! row's own folder; the run readers of the dashboard log none today, so those rows report zero and are saved as time.
//! The server behind the idle sockets allows one connection more than they hold, and the row fails unless the timed
//! request is answered 200.

pub(crate) mod client;
mod jobs;
pub(crate) mod pages;
mod reads;
mod serving;
#[cfg(test)]
mod tests;

use the::dash::http::{DashOptions, Dashboard, HostInfo, Limits, serve};
use the::runs::testing::{EPOCH, Synthetic};
use the::store::Store;

use crate::error::BenchError;
use crate::suite::Suite;

/// Lines of the run behind `dash/run-page/cold` and `dash/stream/backfill-5k`.
const LINES: u64 = 5_000;

/// The same in a quick run.
const QUICK_LINES: u64 = 100;

/// Segments that run is sealed into.
const SEGMENTS: u64 = 5;

/// Runs behind `dash/now/10-runs`.
const DASH_RUNS: usize = 10;

/// The same in a quick run.
const QUICK_RUNS: usize = 3;

/// Runs of those that are live.
const LIVE_RUNS: usize = 3;

/// The same in a quick run.
const QUICK_LIVE_RUNS: usize = 1;

/// Runs of `dash/snapshot/8-runs`.
const SNAPSHOT_RUNS: usize = 8;

/// The same in a quick run.
const QUICK_SNAPSHOT_RUNS: usize = 2;

/// Connections of `dash/cheap/64-idle-sockets` that send nothing.
const IDLE_SOCKETS: usize = 64;

/// The same in a quick run.
const QUICK_IDLE_SOCKETS: usize = 8;

/// Cheap requests of `dash/slow-client`.
const CHEAP_REQUESTS: u64 = 100;

/// The same in a quick run.
const QUICK_CHEAP_REQUESTS: u64 = 10;

/// How long the slow client of `dash/slow-client` waits between two bytes of its head.
const SLOW_BYTE_EVERY: std::time::Duration = std::time::Duration::from_millis(100);

/// Runs the dash suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a server does not start, a request is refused or a stream does not reach the last
/// line of its run.
pub fn dash(suite: &mut Suite) -> Result<(), BenchError> {
  pages::benchmarks(suite)?;
  serving::benchmarks(suite)?;
  jobs::benchmarks(suite)?;

  reads::benchmarks(suite)
}

/// What every server of the suite is told about its host.
pub(crate) fn host() -> HostInfo {
  HostInfo {
    version: "bench".to_owned(),
    built: serde_json::json!([]),
    devices: serde_json::json!([]),
    parts: serde_json::json!({ "slots": [] }),
    numerics: Some(EPOCH.to_owned()),
  }
}

/// The options every server of the suite runs with: a free port on loopback, no control, the fixture registry, and
/// the store's disk never read.
pub(crate) fn options() -> DashOptions {
  let defaults = DashOptions::default();

  DashOptions {
    port: 0,
    control: false,
    registry: Some(the::hub::testing::registry()),
    limits: Limits {
      disk_every: None,
      ..defaults.limits
    },
    ..defaults
  }
}

/// Serves `store` as the suite's servers are served.
///
/// # Errors
///
/// [`BenchError::Other`] when the server cannot start.
pub(crate) fn start(store: &Store) -> Result<Dashboard, BenchError> {
  serve(store, host(), &options()).map_err(BenchError::other)
}

/// Serves `store` as [`start`] does, allowing `connections` open connections.
///
/// # Errors
///
/// [`BenchError::Other`] when the server cannot start.
///
/// # Examples
///
/// Shown in use by the row `dash/cheap/64-idle-sockets`, which opens 64 idle connections on a server that allows 65.
pub(crate) fn start_with_room(store: &Store, connections: usize) -> Result<Dashboard, BenchError> {
  let mut options = options();
  options.limits.connections = connections;

  serve(store, host(), &options).map_err(BenchError::other)
}

/// A finished synthetic run of `lines` lines in `segments` segments, whose seed is `seed`.
pub(crate) fn run_of(seed: u64, segments: u64, lines: u64) -> Synthetic {
  Synthetic {
    seed,
    segments,
    units: (lines / segments).max(1),
    ..Synthetic::default()
  }
}

/// The first 16 hex digits of a run's key: the id the page uses.
pub(crate) fn id_of(key: &the::store::Key) -> String {
  key.to_hex()[..16].to_owned()
}
