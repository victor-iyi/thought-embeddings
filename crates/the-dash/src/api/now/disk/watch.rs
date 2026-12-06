//! The readings of the disk that holds one store, made on their own thread at a cadence, so an answer never waits for
//! one.

use std::fmt;
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use super::{Reading, StoreAttention, disk_of, warning};

/// Reads the disk that holds one store root (or, in a test, any made-up disks) with its bytes; `None` when it does
/// not read.
pub(super) type Lister = dyn Fn() -> Option<Vec<Reading>> + Send + Sync;

/// A finished reading: when it was started, in milliseconds since the Unix epoch, and the disks it found.
#[derive(Debug)]
struct Listing {
  /// When the reading was started.
  at: u64,
  /// The disks read: in a server, the one that holds the store; empty when nothing read.
  disks: Vec<Reading>,
}

/// What a watch knows: the last finished reading, and whether a reader is reading now.
#[derive(Debug, Default)]
struct State {
  /// The last finished reading, `None` before the first.
  last: Option<Arc<Listing>>,
  /// Whether a reader thread is reading now: never more than one.
  reading: bool,
}

/// The disk that holds one store, read with one `statvfs` (or by any lister a test injects), at most once per cadence
/// by at most one thread at a time.
pub(super) struct Watch {
  /// The function that reads the disk.
  list: Arc<Lister>,
  /// The last reading and the reader's flag, shared with the reader thread.
  state: Arc<Mutex<State>>,
}

impl fmt::Debug for Watch {
  /// The last reading and whether a reader runs; the lister is a closure and prints as nothing.
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.debug_struct("Watch")
      .field("state", &*self.state())
      .finish_non_exhaustive()
  }
}

impl Watch {
  /// A watch that reads the disk with `list`.
  pub(super) fn new(list: impl Fn() -> Option<Vec<Reading>> + Send + Sync + 'static) -> Self {
    Self {
      list: Arc::new(list),
      state: Arc::default(),
    }
  }

  /// The state, recovered when a thread panicked while holding it.
  fn state(&self) -> MutexGuard<'_, State> {
    crate::locked(&self.state)
  }

  /// Whether a reader thread is reading now.
  #[cfg(test)]
  pub(super) fn reading(&self) -> bool {
    self.state().reading
  }

  /// The mount of the first disk of the last finished reading, `None` before it or when it read nothing.
  #[cfg(test)]
  pub(super) fn last_mount(&self) -> Option<std::path::PathBuf> {
    let state = self.state();

    state.last.as_ref()?.disks.first().map(|disk| disk.mount.clone())
  }

  // The scan never waits for a reading: it answers from the last finished one (nothing before the first) and, when
  // that is older than `every`, starts a reader unless one runs.
  /// The warning for the store at `root` (already resolved through any link) at `now_ms`, from the last finished
  /// reading; `every` is how old a reading may be before another starts.
  pub(super) fn scan(&self, root: &Path, every: Duration, now_ms: u64) -> Vec<StoreAttention> {
    let every_ms = u64::try_from(every.as_millis()).unwrap_or(u64::MAX);
    let mut state = self.state();
    let outdated = state
      .last
      .as_ref()
      .is_none_or(|listing| now_ms.saturating_sub(listing.at) >= every_ms);
    let start = outdated && !state.reading;

    if start {
      state.reading = true;
    }

    let last = state.last.clone();
    drop(state);

    if start {
      self.start(now_ms);
    }

    let Some(listing) = last else {
      return Vec::new();
    };

    disk_of(root, &listing.disks)
      .and_then(|disk| warning(disk, listing.at))
      .into_iter()
      .collect()
  }

  // One `statvfs` is cheap on a local disk, but on a network file system that stops answering it blocks until the
  // server comes back; on its own thread it never holds up an answer or the stream. The thread is detached and holds
  // only the lister and the state, never the server: a server that stops, or a process that exits, does not wait for
  // a reading still running.
  /// Reads the disk on a new thread and keeps the reading as made at `now_ms`; the caller has set the reader's flag.
  fn start(&self, now_ms: u64) {
    let list = Arc::clone(&self.list);
    let state = Arc::clone(&self.state);
    let started = std::thread::Builder::new()
      .name("disk-reading".to_owned())
      .spawn(move || {
        // A reading that panics or does not read is kept as an empty one, so the next try waits for the cadence too.
        let disks = std::panic::catch_unwind(AssertUnwindSafe(|| list())).ok().flatten();

        if disks.is_none() {
          tracing::warn!("the store's disk did not read");
        }

        let mut state = crate::locked(&state);

        state.last = Some(Arc::new(Listing {
          at: now_ms,
          disks: disks.unwrap_or_default(),
        }));
        state.reading = false;
      });

    if let Err(error) = started {
      tracing::warn!(%error, "the store's disk was not read");
      self.state().reading = false;
    }
  }
}
