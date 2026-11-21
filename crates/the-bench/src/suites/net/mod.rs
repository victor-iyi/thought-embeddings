//! The `net` suite: what a download costs in connections, requests and bytes, and how fast a cancel is seen.
//!
//! | Benchmarks | What one iteration does | The count |
//! |---|---|---|
//! | `fetch/64x1MiB` | downloads 64 files of 1 MiB with the most downloads at once | connections |
//! | `fetch/1x256MiB` | downloads one file of 256 MiB | connections |
//! | `fetch/resume/half` | completes a file whose first half is already on disk as a partial file | bytes sent |
//! | `fetch/cancel/silent-host` | fetches from a host that never answers and cancels a moment in | requests |
//! | `fetch/nothing-to-do` | fetches a dataset whose files are all in place; checks the host was asked nothing | requests |
//! | `net/connects` | the `3 + H` calls of a pin on the shared client: two JSON pages, one file, four range reads | new connections after warm-up |
//! | `net/dns-lookups` | eight calls to a host named `localhost` on the shared client | new connections after warm-up |
//! | `hub/fetch/3-entries` | fetches three models of four files from a replayed Hub, as one work list | connections |
//! | `hub/pin/8-headers` | pins a model of eight weight shards, reading each shard's header | connections |
//! | `hub/add/4-files` | adds the four files of a model from a folder into a fresh store | source bytes read |
//!
//! Every server is the ingest crate's local test server on `127.0.0.1`, started by the row; nothing leaves the
//! machine. The server counts connections, requests and body bytes exactly, so the count column of each row is an
//! exact figure; the other counts of a row are in a note under the table. The cancel row's time starts when the
//! fetch starts, so it holds the pause before the cancel as well as the time the fetch takes to notice it.

mod client;
mod files;
mod hub;
mod rig;
#[cfg(test)]
mod tests;

/// The published files of `server`, as the download rows build them: for a test of the addresses they name.
#[cfg(test)]
pub(crate) fn rig_files(server: &the::ingest::testing::Server) -> Vec<the::ingest::RemoteFile> {
  rig::remote_files(server, 2, 8)
}

use std::time::Duration;

use crate::error::BenchError;
use crate::suite::Suite;

/// Files of `fetch/64x1MiB`.
const FILES: usize = 64;

/// The same in a quick run.
const QUICK_FILES: usize = 8;

/// Bytes of each of those files.
const FILE_BYTES: usize = 1 << 20;

/// The same in a quick run.
const QUICK_FILE_BYTES: usize = 16 << 10;

/// Bytes of the one file of `fetch/1x256MiB`.
const BIG_BYTES: usize = 256 << 20;

/// The same in a quick run.
const QUICK_BIG_BYTES: usize = 256 << 10;

/// Bytes of the file of `fetch/resume/half`, of which the first half is on disk before the fetch.
const RESUME_BYTES: usize = 32 << 20;

/// The same in a quick run.
const QUICK_RESUME_BYTES: usize = 64 << 10;

/// How long the silent host holds a connection before it closes it with nothing sent.
const SILENT_HOLD: Duration = Duration::from_secs(2);

/// The same in a quick run.
const QUICK_SILENT_HOLD: Duration = Duration::from_millis(200);

/// How long into the fetch the cancel is fired.
const CANCEL_AFTER: Duration = Duration::from_millis(50);

/// Files of the dataset `fetch/nothing-to-do` finds in place.
const PRESENT_FILES: usize = 8;

/// Models `hub/fetch/3-entries` fetches.
const ENTRIES: usize = 3;

/// Weight shards of the model `hub/pin/8-headers` pins.
const SHARDS: usize = 8;

/// Runs the net suite.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if a benchmark fails: a download that does not complete, a count that is not the one a
/// row must measure, or a local server that cannot start.
pub fn net(suite: &mut Suite) -> Result<(), BenchError> {
  files::benchmarks(suite)?;
  client::benchmarks(suite)?;

  hub::benchmarks(suite)
}
