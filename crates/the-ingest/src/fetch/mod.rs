//! Downloads a dataset's published files into its source folder.
//!
//! `fetch` runs several downloads at once, the largest first. Each download is checked against the size and
//! SHA-256 its host publishes. Its BLAKE3 fingerprint is computed from the same bytes as they arrive, so the engine
//! never reads a downloaded file again just to hash it.
//!
//! # Failures
//!
//! A failure that may pass is retried: a dropped connection, a host that goes silent, a timeout, a `5xx`, `408` or
//! `429` reply, a body cut short. The retry resumes where the last attempt stopped, after a pause that doubles with
//! each failure in a row, or the longer pause the host asks for. Such a failure is final after `ATTEMPTS` attempts
//! in a row that each added less than a mebibyte past the most the file ever held. A failure that will not pass (a
//! `404`, a local disk error) fails at once. A cancellation ends every wait at once: a reply, a pause, a lock.
//!
//! # Resuming
//!
//! While a file downloads, its bytes are in `<file>.part`. Every 64 MiB written, and once more when an attempt stops
//! (the body ends, the connection breaks, the fetch is cancelled), the file is flushed to disk and, once it is larger
//! than a mebibyte, the hashes of its whole mebibytes are saved in `<file>.part.state`, with the file's size, times
//! and inode. An interrupted fetch leaves both. A process killed outright keeps its last save: the next fetch cuts
//! the partial file back to the size saved then, reads it once, and resumes from there.
//!
//! The next fetch restores the hashes, reads only the end of the partial file that the state does not cover, and
//! asks the host for the rest with an HTTP range request. The state is used only if the file's size, times and
//! inode are still the ones saved with it. A state that is missing, or saved before the file last changed, costs
//! one full read of the partial file. A host that will not resume sends the file again from its start.
//!
//! That read, and every buffer's write and hash, run on the store's leaf lane. With `THE_IO_THREADS=1` the lane has
//! one thread, so while a resumed download reads its partial file no other download writes a buffer.
//!
//! Both files are gone once the download is complete, checked and renamed into place. A fetch holds
//! `<file>.part.lock` while it writes `<file>.part`; a second fetch of the same file waits for it.
//!
//! # Examples
//!
//! A local host publishes one file of the demo dataset (`testing::Demo` and `testing::Server`, behind the `testing`
//! feature). The first fetch downloads it. The second finds it in place and asks the host nothing.
//!
//! ```
//! use the_ingest::testing::{Demo, Server, sha256};
//! use the_ingest::{Fetched, Options, RemoteFile, fetch};
//! use the_store::Store;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let text = "The cat sat.;1 2 3 4\n";
//! let server = Server::files([("S1.csv", text)])?;
//!
//! // What the dataset publishes: where the file is, where it goes, its size and its checksum.
//! let demo = Demo {
//!   remote: Some(vec![RemoteFile {
//!     path: "S1.csv".to_owned(),
//!     url: format!("{}/S1.csv", server.address()),
//!     bytes: Some(text.len() as u64),
//!     sha256: Some(sha256(text.as_bytes())),
//!   }]),
//! };
//!
//! let work = tempfile::tempdir()?;
//! let store = Store::open(work.path().join("store"))?;
//! let root = work.path().join("demo");
//!
//! let first = fetch(&store, &demo, &root, &Options::default())?;
//! assert_eq!(first.files[0].outcome, Fetched::Downloaded);
//! assert_eq!(std::fs::read_to_string(root.join("S1.csv"))?, text);
//!
//! // The store already knows the file's fingerprint: a build will not read the file just to hash it.
//! assert!(store.cached_fingerprint(root.join("S1.csv"))?.is_some());
//!
//! // A file in place at its published size is kept unread.
//! let again = fetch(&store, &demo, &root, &Options::default())?;
//! assert_eq!((again.files[0].outcome, again.downloaded), (Fetched::Present, 0));
//! assert_eq!(server.seen().len(), 1);
//! # Ok(())
//! # }
//! ```

#[cfg_attr(
  not(feature = "net"),
  expect(dead_code, reason = "the joint SHA-256 and BLAKE3 read serves the downloads alone")
)]
mod digest;
#[cfg(feature = "net")]
mod disk;
#[cfg(feature = "net")]
mod download;
mod files;
#[cfg(all(test, feature = "net"))]
mod gauge;
#[cfg_attr(
  not(feature = "net"),
  expect(dead_code, reason = "the block hashes of a partial file serve the downloads alone")
)]
mod hashes;
#[cfg(feature = "net")]
mod listing;
#[cfg_attr(
  not(feature = "net"),
  expect(dead_code, reason = "only a download takes a partial file's lock")
)]
mod lock;
#[cfg(feature = "net")]
mod partial;
#[cfg(feature = "net")]
mod request;
#[cfg(feature = "net")]
pub(crate) mod retry;
#[cfg(feature = "net")]
mod run;
#[cfg_attr(
  not(feature = "net"),
  expect(dead_code, reason = "only a download saves or restores a partial file's state")
)]
mod state;
#[cfg(feature = "net")]
mod stream;
#[cfg(feature = "net")]
pub(crate) mod transport;

use std::path::PathBuf;
use std::time::Duration;

use serde::Serialize;

pub use digest::{sha256_file, sha256_hex};
pub use files::{FetchOptions, Obtained};
#[cfg(feature = "net")]
pub use files::{fetch_files, fetch_files_async};
pub use hashes::hex;
#[cfg(feature = "net")]
pub(crate) use run::fetch_error;
#[cfg(feature = "net")]
pub use run::{fetch, fetch_async};
// The fetch side of a build that runs while its files download.
#[cfg(feature = "net")]
pub(crate) use {
  listing::listed_blocking,
  run::{fetch_dataset, fetch_listed},
};
// What the download modules share; without `net` this module keeps its plain data, constants and digests.
#[cfg(test)]
use run::agent;
#[cfg(feature = "net")]
use {
  retry::Retry,
  run::{TARGET, refuse_shared_paths},
};

// The host's bandwidth, not the cores, bounds a download; a few streams at once fill a link without tripping a host's
// per-client limits.
/// Downloads run at once at most, whatever [`Options::downloads`](crate::Options::downloads) says; also its default.
pub const MAX_DOWNLOADS: usize = 6;

// The runtime bounds the downloads of the whole process by its own copy; the two must agree.
#[cfg(feature = "net")]
const _: () = assert!(MAX_DOWNLOADS == the_io::MAX_DOWNLOADS);

// How long a `done` callback may take before a warning names its file: it runs on a thread of the runtime, where it
// should only mark or send.
/// The longest a `done` callback of a fetch runs before it is warned about.
#[cfg(feature = "net")]
const DONE_WARN_AFTER: Duration = Duration::from_millis(250);

/// Attempts in a row, at a listing page or a file, that may fail before the failure is final.
///
/// Only failures that may pass are counted (a dropped connection, a `503`); one that will not pass is final at once.
/// An attempt that added at least a mebibyte past the most its file ever held starts the count over.
#[cfg_attr(not(feature = "net"), expect(dead_code, reason = "only the downloads retry"))]
pub(crate) const ATTEMPTS: u32 = 4;

/// The suffix of a file being downloaded (`S1.mat.part`); it is renamed into place once complete and checked.
pub const PARTIAL: &str = ".part";

/// How one file was obtained. Serialised in `snake_case`, the form [`Fetched::name`] returns.
///
/// # Examples
///
/// ```
/// use the_ingest::Fetched;
///
/// for outcome in [Fetched::Present, Fetched::Downloaded, Fetched::Resumed] {
///   assert_eq!(serde_json::to_value(outcome)?, outcome.name());
/// }
///
/// assert_eq!(Fetched::Resumed.name(), "resumed");
/// # Ok::<(), serde_json::Error>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Fetched {
  /// It was already in the source folder at its published size (or, with no published size, at any size).
  Present,
  /// It was downloaded now, from its first byte (a `.part` file the host would not resume is dropped).
  Downloaded,
  /// A `.part` file left by an earlier run was completed, its bytes kept.
  Resumed,
}

impl Fetched {
  /// The name a report prints; equal to its serde form.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Present => "present",
      Self::Downloaded => "downloaded",
      Self::Resumed => "resumed",
    }
  }
}

/// One file of a [`FetchSummary`].
#[derive(Debug, Clone)]
pub struct FetchedFile {
  /// Its path relative to the source folder, as the adapter placed it (`sub-01/eeg/sub-01_task-read.csv`).
  pub path: String,
  /// Its size in bytes, as it is on disk now.
  pub bytes: u64,
  /// How it was obtained.
  pub outcome: Fetched,
}

/// What `fetch` did.
#[derive(Debug, Clone)]
pub struct FetchSummary {
  /// The source folder the files were placed under.
  pub root: PathBuf,
  /// Every published file the adapter reads, sorted by path.
  pub files: Vec<FetchedFile>,
  /// Bytes of the files this run completed.
  ///
  /// That is the whole of each downloaded or resumed file, the part of a resumed one that was already on disk
  /// included.
  pub downloaded: u64,
  /// Bytes this run received from the hosts.
  ///
  /// Less than [`FetchSummary::downloaded`] when a file was resumed; more when a host would not resume one and sent
  /// it again from its start.
  pub transferred: u64,
  /// Partial downloads that no file of this fetch will ever complete, relative to the source folder and sorted.
  ///
  /// They are files named `*.part`, and the hashes saved beside one (`*.part.state`, `*.part.state.tmp`), found in
  /// the folders of the fetched files: the remains of a file that is no longer published, or of one that was put
  /// in place by hand. They are reported, not removed.
  pub leftovers: Vec<String>,
  /// Wall time of the whole fetch, listing included.
  pub elapsed: Duration,
}

/// What a fetch is given beyond its options: how it retries, where the OSF API is, and the count of its downloads
/// still writing.
///
/// The public forms pass [`Settings::default`]; the tests pass a fast retry policy and a local API root.
#[cfg(feature = "net")]
#[derive(Debug, Clone)]
pub(crate) struct Settings {
  /// How a failure that may pass is retried, and how long a silent host is waited for.
  pub(super) retry: Retry,
  /// The OSF API root, with no trailing slash, that a [`Remote::Osf`](the_adapter::Remote::Osf) project is listed
  /// under.
  pub(super) osf_api: String,
  /// The downloads that may still write: a blocking caller waits for none to be left before it returns.
  pub(super) writes: lock::Writes,
}

#[cfg(feature = "net")]
impl Default for Settings {
  /// [`Retry::DEFAULT`], the real OSF API, and a fresh count.
  fn default() -> Self {
    Self {
      retry: Retry::DEFAULT,
      osf_api: listing::OSF_API.to_owned(),
      writes: lock::Writes::default(),
    }
  }
}

/// Runs `work` on the runtime and blocks this thread until it ends or `cancel` fires, then until every download of
/// it that still writes (`writes`) has written its last buffer and given up its lock.
///
/// The caller's tracing subscriber and span go with `work`, so what the fetch logs reaches the caller's log. `at`
/// names the work in an error; `instead` is the async form a refusal names.
///
/// # Errors
///
/// What `work` returns; [`IngestError::Cancelled`](the_adapter::IngestError::Cancelled) once `cancel` fires;
/// [`IngestError::WrongThread`](the_adapter::IngestError::WrongThread) on a thread of the runtime or of a rayon pool.
#[cfg(feature = "net")]
fn wait_for<T: Send + 'static>(
  work: impl std::future::Future<Output = Result<T, the_adapter::IngestError>> + Send + 'static,
  cancel: &the_store::Cancel,
  at: &std::path::Path,
  instead: &'static str,
  writes: &lock::Writes,
) -> Result<T, the_adapter::IngestError> {
  use tracing::Instrument as _;
  use tracing::instrument::WithSubscriber as _;

  let work = work.in_current_span().with_current_subscriber();
  let outcome = the_io::block_on(work, cancel).map_err(|error| crate::net::from_io(error.instead(instead), at));

  writes.wait();

  outcome?
}

/// Calls `done` with the result at `index` of a fetch, from the runtime thread that finished it, and warns when it
/// takes longer than [`DONE_WARN_AFTER`]: it should only mark or send. `file` names it in the warning.
#[cfg(feature = "net")]
fn report<T, F: FnMut(usize, &T)>(done: &std::sync::Mutex<F>, index: usize, value: &T, file: &str) {
  debug_assert!(
    rayon::current_thread_index().is_none(),
    "a fetch's `done` callback runs on the runtime, never on a rayon thread"
  );

  let began = std::time::Instant::now();

  (done.lock().unwrap_or_else(std::sync::PoisonError::into_inner))(index, value);

  let took = began.elapsed();

  if took > DONE_WARN_AFTER {
    tracing::warn!(target: TARGET, file, ms = took.as_millis(), "a fetch's `done` callback took long; it should only mark or send");
  }
}

#[cfg(test)]
mod tests;
