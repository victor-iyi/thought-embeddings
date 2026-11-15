//! Test support for this crate's parallel loops: a pool of a chosen size, and a record of which threads took part.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

/// How long a thread waits for another to join it before a test gives up: far longer than any hand-over takes.
const PATIENCE: Duration = Duration::from_secs(60);

/// Runs `work` on a rayon pool of `threads` threads.
///
/// # Panics
///
/// If the pool cannot be built.
pub(crate) fn on_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
  rayon::ThreadPoolBuilder::new()
    .num_threads(threads)
    .build()
    .map_or_else(
      |error| panic!("a pool of {threads} threads: {error}"),
      |pool| pool.install(work),
    )
}

/// The threads that took part in a loop.
#[derive(Default)]
pub(crate) struct Crew {
  /// Every thread that signed in.
  threads: Mutex<HashSet<ThreadId>>,
  /// Whether a second thread has signed in.
  joined: AtomicBool,
  /// Whether a thread waited [`PATIENCE`] for a second one in vain; nobody waits after that.
  alone: AtomicBool,
}

impl Crew {
  /// Signs the calling thread in.
  pub(crate) fn note(&self) {
    let mut threads = self.threads.lock().unwrap_or_else(PoisonError::into_inner);
    threads.insert(std::thread::current().id());

    if threads.len() > 1 {
      self.joined.store(true, Ordering::SeqCst);
    }
  }

  /// Signs the calling thread in, then waits until a second thread has signed in.
  ///
  /// Called from the body of a loop that should be shared, it keeps the first thread from finishing the loop alone
  /// before the others have woken up: the loop ends on one thread only if nobody ever joins it. Once two threads
  /// have met, later calls return at once and record nothing more. If nobody joins within [`PATIENCE`], the wait is
  /// given up for good, so a loop that is not shared ends (and its test fails) instead of hanging.
  pub(crate) fn meet(&self) {
    if self.joined.load(Ordering::SeqCst) {
      return;
    }

    self.note();

    let started = Instant::now();

    while !self.joined.load(Ordering::SeqCst) && !self.alone.load(Ordering::SeqCst) {
      if started.elapsed() >= PATIENCE {
        self.alone.store(true, Ordering::SeqCst);
      }

      std::thread::yield_now();
    }
  }

  /// The threads that signed in, in no order.
  pub(crate) fn threads(&self) -> Vec<ThreadId> {
    let threads = self.threads.lock().unwrap_or_else(PoisonError::into_inner);

    threads.iter().copied().collect()
  }
}
