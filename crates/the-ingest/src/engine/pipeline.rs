//! A fetch and a build side by side: each unit starts once its own files are downloaded and fingerprinted, so the
//! wall time nears the longer of the two rather than their sum.

use std::future::Future;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use rayon::ThreadPool;
use the_adapter::{Adapter, IngestError};
use the_io::{IoError, OnDrop};
use the_store::Store;
use the_store::io::Permits;
use tracing::Instrument as _;
use tracing::instrument::WithSubscriber as _;

use super::ready::{PLAIN_THREAD_FORM, Ready, refuse_waiting_here};
use super::schedule::schedule;
use super::summary::BuildSummary;
use crate::fetch::{FetchSummary, MAX_DOWNLOADS, Settings, fetch_dataset, fetch_listed, listed_blocking};
use crate::jobs::{Options, cores, jobs_cap, total_memory};
use crate::net::{TASK_PANICKED, from_io};

// Each build leg is a thread that schedules units on a pool; two keep the pools busy while a third call downloads.
// A `Permits` value is safe across a fork, so a static is right.
/// Build legs of [`fetch_and_build`] that run at once in this process.
static BUILDS: Permits = Permits::new(2);

/// The name of the thread a build leg runs on.
const BUILD_THREAD: &str = "the-build";

/// Downloads a dataset's files and builds it at once: each unit starts once the files it reads are in place and
/// their fingerprints recorded, so a unit lowers while later files still download.
///
/// The fetch is [`fetch`](crate::fetch()) and the build [`build`](crate::build): the same files, the same
/// [`FetchSummary`] and the same [`BuildSummary`] (keys, indexes and pins) as the one after the other. The fetch
/// starts at once. The build runs on a thread of its own once one of the process's two build slots is free, its
/// units on `pool` (rayon's global pool for `None`); a call that waits for a slot holds no thread. Units and
/// download buffers share one memory budget, so fewer units may run than `options.jobs` asks.
///
/// It returns at once when `options.cancel` fires or the future is dropped; the running units then stop in the
/// background and nothing is pinned. The adapter is `'static`, since it is read on other threads.
///
/// # Errors
///
/// The fetch's error if it failed (the units started keep their artifacts, nothing is pinned), else the build's:
/// as [`fetch`](crate::fetch()) and [`build_as_ready`](crate::build_as_ready), but never
/// [`IngestError::WrongThread`].
///
/// # Examples
///
/// ```
/// use the_ingest::testing::{Demo, Server, sha256};
/// use the_ingest::{Options, RemoteFile, fetch_and_build};
/// use the_store::{Cancel, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let text = "The cat sat.;1 2 3 4\n";
/// let server = Server::files([("S1.csv", text)])?;
///
/// let demo: &'static Demo = Box::leak(Box::new(Demo {
///   remote: Some(vec![RemoteFile {
///     path: "S1.csv".to_owned(),
///     url: format!("{}/S1.csv", server.address()),
///     bytes: Some(text.len() as u64),
///     sha256: Some(sha256(text.as_bytes())),
///   }]),
/// }));
///
/// let work = tempfile::tempdir()?;
/// let store = Store::open(work.path().join("store"))?;
/// let cancel = Cancel::new();
///
/// let both = fetch_and_build(store, demo, work.path().join("demo"), Options::new(cancel.clone()), None);
/// let (fetched, built) = the_io::block_on(both, &cancel)??;
///
/// assert_eq!((fetched.files.len(), built.lowered()), (1, 1));
/// # Ok(())
/// # }
/// ```
pub async fn fetch_and_build(
  store: Store,
  adapter: &'static dyn Adapter,
  root: PathBuf,
  options: Options,
  pool: Option<Arc<ThreadPool>>,
) -> Result<(FetchSummary, BuildSummary), IngestError> {
  let cancel = options.cancel.clone();
  let at = root.clone();
  let options = capped(&options);

  the_io::spawned(
    &cancel,
    OnDrop::Abort,
    TASK_PANICKED,
    move |error| from_io(error, &at),
    move |child| {
      side_by_side(
        store,
        adapter,
        root,
        Options {
          cancel: child,
          ..options
        },
        pool,
      )
    },
  )
  .await
}

/// [`fetch_and_build`] on this thread: the listing here, the downloads on the runtime, the units scheduled from here
/// on the pool this thread hands work to, then the fetch collected.
///
/// It takes none of the process's build slots: it starts no thread, and its caller's thread is the bound. It returns
/// once the downloads have written what they received, as [`fetch`](crate::fetch()) does.
///
/// # Errors
///
/// As [`fetch_and_build`]; [`IngestError::WrongThread`] on a thread of the async runtime or of a rayon pool, where
/// [`fetch_and_build`] is the form to use.
///
/// # Examples
///
/// ```
/// use the_ingest::testing::{Demo, Server, sha256};
/// use the_ingest::{Options, RemoteFile, fetch_and_build_blocking};
/// use the_store::Store;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let text = "The cat sat.;1 2 3 4\n";
/// let server = Server::files([("S1.csv", text)])?;
///
/// let demo = Demo {
///   remote: Some(vec![RemoteFile {
///     path: "S1.csv".to_owned(),
///     url: format!("{}/S1.csv", server.address()),
///     bytes: Some(text.len() as u64),
///     sha256: Some(sha256(text.as_bytes())),
///   }]),
/// };
///
/// let work = tempfile::tempdir()?;
/// let store = Store::open(work.path().join("store"))?;
///
/// let (fetched, built) = fetch_and_build_blocking(&store, &demo, &work.path().join("demo"), &Options::default())?;
/// assert_eq!((fetched.files.len(), built.lowered()), (1, 1));
/// # Ok(())
/// # }
/// ```
pub fn fetch_and_build_blocking(
  store: &Store,
  adapter: &dyn Adapter,
  root: &Path,
  options: &Options,
) -> Result<(FetchSummary, BuildSummary), IngestError> {
  refuse_waiting_here()?;

  let started = Instant::now();
  let options = capped(options);
  let settings = Settings::default();
  let files = listed_blocking(store, adapter, root, &options, &settings)?;
  let writes = settings.writes.clone();
  let runtime = the_io::try_runtime().map_err(|error| from_io(error, root))?;

  let ready = Arc::new(Ready::new());
  let marks = Arc::clone(&ready);

  let fetch = closing(
    fetch_listed(
      store.clone(),
      adapter.id().to_string(),
      files,
      root.to_path_buf(),
      options.clone(),
      settings,
      move |_, file| marks.mark(&file.path),
    ),
    Arc::clone(&ready),
  );

  let task = runtime.spawn(fetch.in_current_span().with_current_subscriber());
  let built = schedule(store, adapter, root, &options, &ready, None);

  let fetched = the_io::block_on(task, &options.cancel)
    .map_err(|error| from_io(error.instead(PLAIN_THREAD_FORM), root))
    .and_then(|joined| joined.map_err(|error| joined_error(&error, root)))
    .and_then(|fetched| fetched);

  writes.wait();

  let mut fetched = fetched?;

  // The listing counts in the whole fetch's time, as a fetch reports it.
  fetched.elapsed = started.elapsed();

  Ok((fetched, built?))
}

/// The fetch and the build leg of one [`fetch_and_build`], awaited together on the runtime.
///
/// # Errors
///
/// The fetch's error first, else the build's.
async fn side_by_side(
  store: Store,
  adapter: &'static dyn Adapter,
  root: PathBuf,
  options: Options,
  pool: Option<Arc<ThreadPool>>,
) -> Result<(FetchSummary, BuildSummary), IngestError> {
  let ready = Arc::new(Ready::new());
  let marks = Arc::clone(&ready);

  let fetch = closing(
    fetch_dataset(
      store.clone(),
      adapter,
      root.clone(),
      options.clone(),
      Settings::default(),
      move |_, file| marks.mark(&file.path),
    ),
    Arc::clone(&ready),
  );

  // Polled in this order, so the fetch has started before the build leg asks for its slot.
  let (fetched, built) = tokio::join!(fetch, build_leg(store, adapter, root, options, ready, pool));

  Ok((fetched?, built?))
}

/// The build leg: once a build slot is free, a plain thread that holds it for its whole life and schedules the units.
///
/// # Errors
///
/// The build's error; [`IngestError::Cancelled`] if `options.cancel` fires while it waits for a slot;
/// [`IngestError::Io`] if the thread cannot start; a panic of the thread as `from_io` maps it.
async fn build_leg(
  store: Store,
  adapter: &'static dyn Adapter,
  root: PathBuf,
  options: Options,
  ready: Arc<Ready>,
  pool: Option<Arc<ThreadPool>>,
) -> Result<BuildSummary, IngestError> {
  let permit = tokio::select! {
    biased;
    () = options.cancel.cancelled() => return Err(IngestError::Cancelled),
    permit = BUILDS.acquire() => permit,
  };

  let (sender, receiver) = tokio::sync::oneshot::channel();
  let at = root.clone();

  std::thread::Builder::new()
    .name(BUILD_THREAD.to_owned())
    .spawn(move || {
      let _permit = permit;
      let _live = gauge::Live::enter();

      let built = schedule(&store, adapter, &root, &options, &ready, pool.as_deref());

      // A caller that has gone wants no answer.
      let _ = sender.send(built);
    })
    .map_err(|error| IngestError::io(&at, error))?;

  receiver.await.unwrap_or_else(|_| {
    Err(from_io(
      IoError::Panicked {
        what: "a build thread panicked".to_owned(),
      },
      &at,
    ))
  })
}

/// Releases a [`Ready`] when dropped: it abandons it unless the fetch closed it first.
struct Abandon(Option<Arc<Ready>>);

impl Drop for Abandon {
  fn drop(&mut self) {
    if let Some(ready) = self.0.take() {
      ready.abandon();
    }
  }
}

/// Awaits `fetch`, then closes `ready` when it succeeded and abandons it otherwise: also when the future panics or
/// is dropped, so a build waiting on `ready` is never left waiting.
///
/// # Errors
///
/// What `fetch` returns.
async fn closing(
  fetch: impl Future<Output = Result<FetchSummary, IngestError>>,
  ready: Arc<Ready>,
) -> Result<FetchSummary, IngestError> {
  let mut release = Abandon(Some(Arc::clone(&ready)));
  let fetched = fetch.await;

  if fetched.is_ok() {
    release.0 = None;
    ready.close();
  }

  fetched
}

/// `options` with its units capped by memory: half of it, less the buffers of its downloads, shared by its units.
fn capped(options: &Options) -> Options {
  let streams = options.downloads.clamp(1, MAX_DOWNLOADS);

  Options {
    jobs: options.jobs.min(jobs_cap(total_memory(), cores(), streams)),
    ..options.clone()
  }
}

/// A fetch task that ended without a value, as an error naming `root`.
fn joined_error(error: &tokio::task::JoinError, root: &Path) -> IngestError {
  if error.is_panic() {
    from_io(
      IoError::Panicked {
        what: "a fetch task panicked".to_owned(),
      },
      root,
    )
  } else {
    IngestError::Cancelled
  }
}

/// A count of the build threads alive, which the tests read; nothing outside them.
mod gauge {
  #[cfg(test)]
  use std::sync::atomic::{AtomicUsize, Ordering};

  /// Build threads alive now.
  #[cfg(test)]
  pub(super) static LIVE: AtomicUsize = AtomicUsize::new(0);

  /// The most build threads that were alive at once.
  #[cfg(test)]
  pub(super) static MOST: AtomicUsize = AtomicUsize::new(0);

  /// One build thread, counted while it lives (in tests only).
  pub(super) struct Live;

  impl Live {
    /// Counts this thread.
    pub(super) fn enter() -> Self {
      #[cfg(test)]
      {
        let now = LIVE.fetch_add(1, Ordering::AcqRel) + 1;
        MOST.fetch_max(now, Ordering::AcqRel);
      }

      Self
    }
  }

  impl Drop for Live {
    fn drop(&mut self) {
      #[cfg(test)]
      LIVE.fetch_sub(1, Ordering::AcqRel);
    }
  }
}

#[cfg(test)]
mod tests;
