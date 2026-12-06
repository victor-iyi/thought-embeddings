//! The download of a dataset's published files: what only a build with the `net` feature has.

use std::collections::BTreeSet;
use std::fs;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use the_adapter::{Adapter, IngestError, RemoteFile};
use the_io::{IoError, OnDrop};
use the_store::Store;
use the_store::io::Lane;
use tracing::field::Empty;
use tracing::{Instrument as _, info, info_span, warn};
use tracing_indicatif::span_ext::IndicatifSpanExt as _;

use super::download::Fetcher;
use super::listing::{listed_async, listed_blocking};
use super::retry::Retry;
use super::state::is_remains;
use super::{FetchSummary, Fetched, FetchedFile, MAX_DOWNLOADS, Settings, report, wait_for};
use crate::jobs::{Options, Results, settle};
use crate::net::{Client, TASK_PANICKED, from_io, without_query};

// A log filter and a host's logger name are made from an event's target, so the fetch's events keep this one
// whichever of its files their code is in.
/// The `tracing` target of every event and span of a fetch.
pub(super) const TARGET: &str = concat!(env!("CARGO_CRATE_NAME"), "::fetch");

/// The async form a blocking [`fetch`] names when it is refused.
const FETCH_ASYNC: &str = "the_ingest::fetch_async";

/// Downloads every published file `adapter` reads that `root` lacks.
///
/// The adapter's [`Remote`](the_adapter::Remote) says where the files are: fixed URLs, or an OSF project whose
/// storage is listed. Of a listing, only the folders [`Adapter::descend`] accepts are read, and only the files
/// [`Adapter::place`] maps to a local path are downloaded. `root` and the folders under it are created as needed.
///
/// At most `options.downloads` files download at once, and never more than [`MAX_DOWNLOADS`], the largest first.
/// They run on the async runtime, so neither the machine's cores nor the rayon pool the caller runs on bound them;
/// the process as a whole never runs more than `THE_DOWNLOADS` exchanges at once (at most [`MAX_DOWNLOADS`]).
/// The listing's pages are fetched on the runtime too, a round at a time, while the adapter reads them on this
/// thread.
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
/// from where it stopped. A cancellation takes effect at once. This call then returns once every download has
/// written what it received and saved its hashes, so the partial files are ready for the next fetch.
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
/// - [`IngestError::Io`] if the async runtime or the store's file threads cannot be started.
/// - [`IngestError::Cancelled`] if `options.cancel` fires; finished files are kept and partial ones resume next time.
/// - [`IngestError::WrongThread`] on a thread of the async runtime or of a rayon pool, where blocking could stall or
///   deadlock; [`fetch_async`] is the form to use there.
///
/// One case cannot be detected. A file published with neither a size nor a SHA-256, and served with neither a
/// `content-length` nor chunked encoding, ends only when the host closes the connection. A connection dropped early
/// then looks like the end of the file, and the short file is kept. OSF publishes both size and checksum, so only
/// [`Remote::Files`](the_adapter::Remote::Files) entries that give neither run this risk.
///
/// # Examples
///
/// The [module's example](super) downloads a file from a local host and fetches again. The `resume_build` example
/// (`cargo run -p the-ingest --example resume_build`) shows a build picking up after an interrupted one.
pub fn fetch(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
) -> Result<FetchSummary, IngestError> {
  fetch_in(store, adapter, root, options, Settings::default())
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
#[cfg(test)]
pub(super) fn fetch_with(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  retry: &Retry,
  osf_api: &str,
) -> Result<FetchSummary, IngestError> {
  let settings = Settings {
    retry: *retry,
    osf_api: osf_api.to_owned(),
    ..Settings::default()
  };

  fetch_in(store, adapter, root, options, settings)
}

/// [`fetch`] with its settings given: the listing on this thread, a round of pages at a time, then the downloads on
/// the runtime while this thread waits for them and for their writes.
///
/// # Errors
///
/// As [`fetch`].
fn fetch_in(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
  settings: Settings,
) -> Result<FetchSummary, IngestError> {
  let started = Instant::now();
  let files = listed_blocking(store, adapter, root, options, &settings)?;

  let writes = settings.writes.clone();

  let work = fetch_listed(
    store.clone(),
    adapter.id().to_string(),
    files,
    root.to_path_buf(),
    options.clone(),
    settings,
    |_, _| {},
  );

  let mut summary = wait_for(work, &options.cancel, root, FETCH_ASYNC, &writes)?;

  // The listing counts in the whole fetch's time.
  summary.elapsed = started.elapsed();

  Ok(summary)
}

/// [`fetch`] awaited: the listing and the downloads run on the async runtime, and this future waits for them.
///
/// It returns as soon as `options.cancel` fires, or the future is dropped (which fires the work's own cancel); the
/// downloads then write what they received and save their hashes in the background. The adapter is `'static`, since
/// it is read on the runtime.
///
/// # Errors
///
/// As [`fetch`], but never [`IngestError::WrongThread`].
///
/// # Examples
///
/// ```
/// use the_ingest::testing::{Demo, Server, sha256};
/// use the_ingest::{Options, RemoteFile, fetch_async};
/// use the_store::{Cancel, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let server = Server::files([("S1.csv", "The cat sat.;1 2 3 4\n")])?;
///
/// let demo: &'static Demo = Box::leak(Box::new(Demo {
///   remote: Some(vec![RemoteFile {
///     path: "S1.csv".to_owned(),
///     url: format!("{}/S1.csv", server.address()),
///     bytes: Some(21),
///     sha256: Some(sha256(b"The cat sat.;1 2 3 4\n")),
///   }]),
/// }));
///
/// let work = tempfile::tempdir()?;
/// let store = Store::open(work.path().join("store"))?;
/// let root = work.path().join("demo");
/// let cancel = Cancel::new();
///
/// let fetched = fetch_async(store, demo, root.clone(), Options::new(cancel.clone()));
/// let summary = the_io::block_on(fetched, &cancel)??;
///
/// assert_eq!(summary.files.len(), 1);
/// assert!(root.join("S1.csv").exists());
/// # Ok(())
/// # }
/// ```
pub async fn fetch_async(
  store: Store,
  adapter: &'static dyn Adapter,
  root: PathBuf,
  options: Options,
) -> Result<FetchSummary, IngestError> {
  let cancel = options.cancel.clone();
  let at = root.clone();

  the_io::spawned(
    &cancel,
    OnDrop::Abort,
    TASK_PANICKED,
    move |error| from_io(error, &at),
    move |child| {
      fetch_dataset(
        store,
        adapter,
        root,
        Options {
          cancel: child,
          ..options
        },
        Settings::default(),
        |_, _| {},
      )
    },
  )
  .await
}

/// The adapter form of a fetch, awaited: the listing (if the adapter names an OSF project) and the downloads.
///
/// `done` is called with each file's input index and how it was obtained, as soon as it is in place and its
/// fingerprint recorded. It runs on a thread of the runtime and should only mark or send.
///
/// # Errors
///
/// As [`fetch`], but never [`IngestError::WrongThread`].
pub(crate) async fn fetch_dataset(
  store: Store,
  adapter: &'static dyn Adapter,
  root: PathBuf,
  options: Options,
  settings: Settings,
  done: impl FnMut(usize, &FetchedFile) + Send + 'static,
) -> Result<FetchSummary, IngestError> {
  let started = Instant::now();
  let files = listed_async(&store, adapter, &root, &options, &settings).await?;

  let mut summary = fetch_listed(store, adapter.id().to_string(), files, root, options, settings, done).await?;
  summary.elapsed = started.elapsed();

  Ok(summary)
}

/// The downloads of a listed fetch, awaited: every file of `files` that `root` lacks, at most `options.downloads`
/// at once, the largest first; `dataset` names the fetch in its log and progress bar.
///
/// `done` is called with each file's index in `files` and how it was obtained (those already in place included), as
/// soon as it is in place and its fingerprint recorded. It runs on a thread of the runtime and should only mark or
/// send; one that takes longer than a moment is warned about.
///
/// # Errors
///
/// As [`fetch`] from the downloads on, but never [`IngestError::WrongThread`].
pub(crate) async fn fetch_listed(
  store: Store,
  dataset: String,
  files: Vec<RemoteFile>,
  root: PathBuf,
  options: Options,
  settings: Settings,
  done: impl FnMut(usize, &FetchedFile) + Send + 'static,
) -> Result<FetchSummary, IngestError> {
  let started = Instant::now();

  if options.cancel.is_cancelled() {
    return Err(IngestError::Cancelled);
  }

  refuse_shared_paths(&files, &root)?;

  // Largest first, so the longest download does not start last; `done` names the input index.
  let mut order: Vec<usize> = (0..files.len()).collect();
  order.sort_by(|a, b| {
    files[*b]
      .bytes
      .cmp(&files[*a].bytes)
      .then_with(|| files[*a].path.cmp(&files[*b].path))
  });

  let total: u64 = files.iter().filter_map(|f| f.bytes).sum();
  info!(target: TARGET, dataset, files = files.len(), bytes = total, root = %root.display(), "fetching");

  let overall = info_span!(target: TARGET, "fetch", dataset, indicatif.pb_show = Empty);
  overall.pb_set_length(total);

  let downloads_of = Fetcher {
    store: Some(store),
    client: agent(settings.retry.stall),
    root: root.clone(),
    cancel: options.cancel.clone(),
    retry: settings.retry,
    overall: overall.clone(),
    credited: Arc::new(AtomicU64::new(0)),
    transferred: Arc::new(AtomicU64::new(0)),
    writes: settings.writes,
  };

  let done = Mutex::new(done);
  let limit = downloads(options.downloads);

  let results = the_io::ordered(order.len(), limit, options.cancel.clone(), |position, _| {
    let (index, fetcher, files, done) = (order[position], &downloads_of, &files, &done);

    async move {
      let file = &files[index];
      let got = fetcher.fetch_file(file).await;

      if let Ok(fetched) = &got {
        report(done, index, fetched, &file.path);
      }

      Ok::<_, Halted>((index, got))
    }
  })
  .instrument(overall)
  .await
  .map_err(|Halted(error)| from_io(error, &root))?;

  let results: Results<FetchedFile> = results;
  let mut fetched = settle(&files, results, &options.cancel, |file| file.path.clone())?;

  fetched.sort_by(|a, b| a.path.cmp(&b.path));

  let downloaded = fetched
    .iter()
    .filter(|f| f.outcome != Fetched::Present)
    .map(|f| f.bytes)
    .sum();

  let named = fetched.clone();
  let leftovers = the_io::blocking(Lane::Leaf, &options.cancel, {
    let root = root.clone();
    move |_| leftovers(&root, &named)
  })
  .await
  .map_err(|error| from_io(error, &root))?;

  let summary = FetchSummary {
    root: root.clone(),
    leftovers,
    files: fetched,
    downloaded,
    transferred: downloads_of.transferred.load(Ordering::Relaxed),
    elapsed: started.elapsed(),
  };

  for leftover in &summary.leftovers {
    warn!(target: TARGET, root = %root.display(), file = %leftover, "a partial download no fetched file will complete; remove it");
  }

  info!(
    target: TARGET,
    files = summary.files.len(),
    downloaded = summary.downloaded,
    transferred = summary.transferred,
    seconds = summary.elapsed.as_secs_f64(),
    "fetched"
  );

  Ok(summary)
}

/// Why `ordered` stopped a fetch's downloads: the runtime's refusal or a cancel, never a file's own failure.
pub(super) struct Halted(pub(super) IoError);

impl From<IoError> for Halted {
  fn from(error: IoError) -> Self {
    Self(error)
  }
}

/// Downloads at once for an asked number: 0 counts as 1, and more than [`MAX_DOWNLOADS`] as that many.
pub(super) fn downloads(asked: usize) -> NonZeroUsize {
  NonZeroUsize::new(asked.clamp(1, MAX_DOWNLOADS)).unwrap_or(NonZeroUsize::MIN)
}

/// The HTTP client of a fetch: the process's pool, a silent host waited for `stall`.
pub(super) fn agent(stall: Duration) -> Client {
  Client::shared().with_retry(Retry {
    stall,
    ..Retry::DEFAULT
  })
}

// Every file of the fetch is in place by now: each download renamed its partial file away and removed the hashes
// saved beside it. Whatever is still named like one belongs to a file that is no longer published, or to one that
// was put in place by hand while a download of it had been interrupted.
/// The partial downloads left in the folders of `fetched` once every one of those files is in place.
///
/// Only the folders the fetched files are in are listed, each once; a folder that cannot be listed reports nothing.
/// It lists folders, so it runs off the async runtime (on the leaf lane in a fetch).
pub(super) fn leftovers(root: &Path, fetched: &[FetchedFile]) -> Vec<String> {
  debug_assert!(
    !the_store::io::on_runtime(),
    "listing folders never runs on the async runtime"
  );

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

/// An [`IngestError::Fetch`] naming `url`, without its query string (which may carry a signature), and `reason`.
pub(crate) fn fetch_error(url: &str, reason: &dyn std::fmt::Display) -> IngestError {
  IngestError::Fetch {
    url: without_query(url).to_owned(),
    reason: reason.to_string(),
  }
}

// Two downloads placed at one path would write one `.part` file at once and interleave their bytes.
/// Refuses a listing that places two files at the same local path; `files` keeps its order.
///
/// `root` is the source folder, used only to name the shared path in the error.
///
/// # Errors
///
/// [`IngestError::Unrecognised`] naming the first path two files share.
pub(super) fn refuse_shared_paths(files: &[RemoteFile], root: &Path) -> Result<(), IngestError> {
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
