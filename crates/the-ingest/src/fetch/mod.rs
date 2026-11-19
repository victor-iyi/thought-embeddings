//! Downloads a dataset's published files into its source folder.
//!
//! [`fetch`] runs several downloads at once, the largest first. Each download is checked against the size and
//! SHA-256 its host publishes. Its BLAKE3 fingerprint is computed from the same bytes as they arrive, so the engine
//! never reads a downloaded file again just to hash it.
//!
//! # Failures
//!
//! A failure that may pass is retried: a dropped connection, a host that goes silent, a timeout, a `5xx`, `408` or
//! `429` reply, a body cut short. The retry resumes where the last attempt stopped, after a pause that doubles with
//! each failure in a row, or the longer pause the host asks for. Such a failure is final after `ATTEMPTS` attempts
//! in a row that each added less than a mebibyte past the most the file ever held. A failure that will not pass (a
//! `404`, a local disk error) fails at once. A cancellation is honoured before every read of a reply and during a
//! pause.
//!
//! # Resuming
//!
//! While a file downloads, its bytes are in `<file>.part`. When an attempt stops (the body ends, the connection
//! breaks, the fetch is cancelled), the file is flushed to disk. If it is larger than a mebibyte, the hashes of its
//! whole mebibytes are then saved in `<file>.part.state`, with the file's size, times and inode. An interrupted
//! fetch leaves both. A process killed outright saves no new state.
//!
//! The next fetch restores the hashes, reads only the end of the partial file that the state does not cover, and
//! asks the host for the rest with an HTTP range request. The state is used only if the file's size, times and
//! inode are still the ones saved with it. A state that is missing, or saved before the file last changed, costs
//! one full read of the partial file. A host that will not resume sends the file again from its start.
//!
//! Both files are gone once the download is complete, checked and renamed into place.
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

mod digest;
mod download;
mod files;
mod hashes;
mod listing;
mod lock;
mod partial;
mod request;
mod retry;
mod state;

use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde::Serialize;
use the_adapter::{Adapter, IngestError, Remote, RemoteFile};
use the_store::Store;
use tracing::field::Empty;
use tracing::{info, info_span, warn};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use crate::jobs::{Options, run, settle};
pub use digest::{sha256_file, sha256_hex};
use download::Fetcher;
pub use files::{FetchOptions, Obtained, fetch_files};
pub use hashes::hex;
use listing::{MAX_PAGES, OSF_API, list_osf, osf_listing};
use retry::Retry;
use state::is_remains;

// A log filter and a host's logger name are made from an event's target, so the fetch's events keep this one
// whichever of its files their code is in.
/// The `tracing` target of every event and span of a fetch.
const TARGET: &str = module_path!();

// The host's bandwidth, not the cores, bounds a download; a few streams at once fill a link without tripping a host's
// per-client limits.
/// Downloads run at once at most, whatever [`Options::downloads`] says; also its default.
pub const MAX_DOWNLOADS: usize = 6;

/// Attempts in a row, at a listing page or a file, that may fail before the failure is final.
///
/// Only failures that may pass are counted (a dropped connection, a `503`); one that will not pass is final at once.
/// An attempt that added at least a mebibyte past the most its file ever held starts the count over.
pub(crate) const ATTEMPTS: u32 = 4;

/// The suffix of a file being downloaded (`S1.mat.part`); it is renamed into place once complete and checked.
pub const PARTIAL: &str = ".part";

// A host that accepts a connection and then never answers would otherwise hang the fetch for good. The body has no
// overall limit, since a large file legitimately streams for hours; each read of it has one (`Retry::stall`).
/// The longest wait for a reply's headers once a request is sent.
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(60);

/// The longest wait to connect to a host.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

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

/// What [`fetch`] did.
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

/// Downloads every published file `adapter` reads that `root` lacks.
///
/// The adapter's [`Remote`] says where the files are: fixed URLs, or an OSF project whose storage is listed. Of a
/// listing, only the folders [`Adapter::descend`] accepts are read, and only the files [`Adapter::place`] maps to a
/// local path are downloaded. `root` and the folders under it are created as needed.
///
/// At most `options.downloads` files download at once, and never more than [`MAX_DOWNLOADS`], the largest first. They
/// run on threads of the fetch's own, so neither the machine's cores nor the rayon pool the caller runs on bound
/// them.
///
/// A file already at its published size is kept unread. A `<file>.part` left by an interrupted run is resumed with
/// an HTTP range request, after reading only the end of it that its saved hashes (`<file>.part.state`) do not
/// cover. A host that ignores the range sends the file again from its start.
///
/// Every download is checked against its published size and SHA-256 as it arrives. Its BLAKE3 fingerprint is
/// recorded in the store's source cache from the same bytes, so a later [`build`](crate::build) does not read the
/// file to hash it.
///
/// A host that stops sending in the middle of a reply is given up on after a minute, and the download is retried
/// from where it stopped. A cancellation therefore takes effect within that minute at the latest, and at once
/// while bytes arrive or a retry pauses.
///
/// # Errors
///
/// - [`IngestError::NoRemote`] if the adapter names no remote source.
/// - [`IngestError::Fetch`] if the listing cannot be read after `ATTEMPTS` tries, or is malformed.
/// - [`IngestError::Unrecognised`] if two published files are placed at the same path.
/// - [`IngestError::Files`] if any file failed, naming each with its error. The other files are kept. A file fails
///   when:
///   - its download still fails after `ATTEMPTS` tries in a row that got no further, or fails for good;
///   - it is already there at another size than the published one ([`IngestError::Unrecognised`]; the file is left
///     alone);
///   - its bytes do not match the published checksum ([`IngestError::Checksum`]; the partial file is removed, after
///     one more download from the start if it had been resumed);
///   - the filesystem fails, or the store cannot record the fingerprint.
/// - [`IngestError::Io`] if the fetch's threads cannot be started.
/// - [`IngestError::Cancelled`] if `options.cancel` fires; finished files are kept and partial ones resume next time.
///
/// One case cannot be detected. A file published with neither a size nor a SHA-256, and served with neither a
/// `content-length` nor chunked encoding, ends only when the host closes the connection. A connection dropped early
/// then looks like the end of the file, and the short file is kept. OSF publishes both size and checksum, so only
/// [`Remote::Files`] entries that give neither run this risk.
///
/// # Examples
///
/// The [module's example](self) downloads a file from a local host and fetches again. The `resume_build` example
/// (`cargo run -p the-ingest --example resume_build`) shows a build picking up after an interrupted one.
pub fn fetch(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
) -> Result<FetchSummary, IngestError> {
  fetch_with(store, adapter, root, options, &Retry::DEFAULT, OSF_API)
}

/// [`fetch`] with its retry policy and OSF API root given, so tests can run it fast against a local server.
///
/// # Arguments
///
/// * `retry` - how often and after what pause a failure that may pass is retried, and how long a silent host is
///   waited for.
/// * `osf_api` - the OSF API root, with no trailing slash, that a [`Remote::Osf`] project is listed under.
///
/// # Errors
///
/// As [`fetch`].
fn fetch_with(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  retry: &Retry,
  osf_api: &str,
) -> Result<FetchSummary, IngestError> {
  let started = Instant::now();

  let Some(remote) = adapter.remote() else {
    return Err(IngestError::NoRemote(adapter.id().to_owned()));
  };

  options.cancel.check()?;

  let agent = agent(retry.stall);
  let streams = options.downloads.clamp(1, MAX_DOWNLOADS);

  let pool = download_pool(streams, "the-ingest fetch", root)?;

  let mut files = match remote {
    Remote::Osf { project } => pool.install(|| {
      list_osf(
        &agent,
        adapter,
        &osf_listing(osf_api, project),
        retry,
        &options.cancel,
        MAX_PAGES,
      )
    })?,
    Remote::Files(files) => files,
  };

  refuse_shared_paths(&files, root)?;
  // Largest first, so the longest download does not start last.
  files.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.path.cmp(&b.path)));

  let total: u64 = files.iter().filter_map(|f| f.bytes).sum();
  info!(dataset = adapter.id(), files = files.len(), bytes = total, root = %root.display(), "fetching");

  let overall = info_span!("fetch", dataset = adapter.id(), indicatif.pb_show = Empty);
  overall.pb_set_length(total);

  let entered = overall.enter();
  let (credited, transferred) = (AtomicU64::new(0), AtomicU64::new(0));

  let downloads = Fetcher {
    store: Some(store),
    agent: &agent,
    root,
    cancel: &options.cancel,
    retry,
    header: None,
    overall: &overall,
    credited: &credited,
    transferred: &transferred,
  };

  let results = pool.install(|| run(&files, streams, &options.cancel, |file| downloads.fetch_file(file)));
  drop(entered);

  let mut fetched = settle(&files, results, &options.cancel, |file| file.path.clone())?;
  fetched.sort_by(|a, b| a.path.cmp(&b.path));

  let downloaded = fetched
    .iter()
    .filter(|f| f.outcome != Fetched::Present)
    .map(|f| f.bytes)
    .sum();

  let summary = FetchSummary {
    root: root.to_path_buf(),
    leftovers: leftovers(root, &fetched),
    files: fetched,
    downloaded,
    transferred: transferred.load(Ordering::Relaxed),
    elapsed: started.elapsed(),
  };

  for leftover in &summary.leftovers {
    warn!(root = %root.display(), file = %leftover, "a partial download no fetched file will complete; remove it");
  }

  info!(
    files = summary.files.len(),
    downloaded = summary.downloaded,
    transferred = summary.transferred,
    seconds = summary.elapsed.as_secs_f64(),
    "fetched"
  );

  Ok(summary)
}

/// The HTTP client every request of one fetch shares; it pools connections per host.
///
/// `stall` is the longest it waits for the next bytes of a reply.
fn agent(stall: Duration) -> ureq::Agent {
  ureq::Agent::config_builder()
    .timeout_connect(Some(CONNECT_TIMEOUT))
    .timeout_recv_response(Some(RESPONSE_TIMEOUT))
    .timeout_per_read(Some(stall))
    .user_agent(concat!("thought-embeddings/", env!("CARGO_PKG_VERSION")))
    .build()
    .into()
}

// Every file of the fetch is in place by now: each download renamed its partial file away and removed the hashes
// saved beside it. Whatever is still named like one belongs to a file that is no longer published, or to one that
// was put in place by hand while a download of it had been interrupted.
/// The partial downloads left in the folders of `fetched` once every one of those files is in place.
///
/// Only the folders the fetched files are in are listed, each once; a folder that cannot be listed reports nothing.
fn leftovers(root: &Path, fetched: &[FetchedFile]) -> Vec<String> {
  let placed: BTreeSet<&str> = fetched.iter().map(|file| file.path.as_str()).collect();

  let folders: BTreeSet<&str> = placed
    .iter()
    .map(|path| path.rsplit_once('/').map_or("", |(folder, _)| folder))
    .collect();

  let mut left = Vec::new();

  // Sequential: a fetch has a handful of folders, and each costs one listing.
  for folder in folders {
    let Ok(entries) = fs::read_dir(root.join(folder)) else {
      continue;
    };

    for entry in entries.flatten() {
      let Ok(name) = entry.file_name().into_string() else {
        continue;
      };

      let path = if folder.is_empty() {
        name
      } else {
        format!("{folder}/{name}")
      };

      if is_remains(&path) && !placed.contains(path.as_str()) {
        left.push(path);
      }
    }
  }

  left.sort_unstable();

  left
}

/// An [`IngestError::Fetch`] naming `url` and `reason`.
fn fetch_error(url: &str, reason: &dyn std::fmt::Display) -> IngestError {
  IngestError::Fetch {
    url: url.to_owned(),
    reason: reason.to_string(),
  }
}

// A download waits on the network, not on a core, and each one blocks its thread. On threads of their own, the
// downloads are as many as asked for however few threads the caller's pool has, and take none of its threads.
/// A pool of `streams` download threads named `name` and their index; `at` names the folder in the error.
///
/// # Errors
///
/// [`IngestError::Io`] at `at` if the threads cannot be started.
fn download_pool(streams: usize, name: &'static str, at: &Path) -> Result<rayon::ThreadPool, IngestError> {
  rayon::ThreadPoolBuilder::new()
    .num_threads(streams)
    .thread_name(move |index| format!("{name} {index}"))
    .build()
    .map_err(|error| IngestError::io(at, std::io::Error::other(error)))
}

// Two downloads placed at one path would write one `.part` file at once and interleave their bytes.
/// Refuses a listing that places two files at the same local path; `files` keeps its order.
///
/// `root` is the source folder, used only to name the shared path in the error.
///
/// # Errors
///
/// [`IngestError::Unrecognised`] naming the first path two files share.
fn refuse_shared_paths(files: &[RemoteFile], root: &Path) -> Result<(), IngestError> {
  // Sorted references, so the caller's list keeps its order and no file is copied.
  let mut sorted: Vec<&RemoteFile> = files.iter().collect();
  sorted.sort_unstable_by(|a, b| a.path.cmp(&b.path));

  match sorted.windows(2).find(|pair| pair[0].path == pair[1].path) {
    Some(pair) => Err(IngestError::Unrecognised {
      path: root.join(&pair[0].path),
      reason: format!(
        "two published files are placed here: {} and {}",
        pair[0].url, pair[1].url
      ),
    }),
    None => Ok(()),
  }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected result")]
mod tests;
