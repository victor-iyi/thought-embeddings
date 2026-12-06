//! What the tests watch of each publish: the thread it runs on, how many started and ended, and a delay to hold it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// The name of each thread a publish ran on.
pub(crate) static THREADS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// How long each publish waits before it starts; zero unless a test sets it.
pub(crate) static DELAY: Mutex<Duration> = Mutex::new(Duration::ZERO);

/// Publishes started.
pub(crate) static STARTED: AtomicUsize = AtomicUsize::new(0);

/// Publishes ended.
pub(crate) static FINISHED: AtomicUsize = AtomicUsize::new(0);

/// One publish under watch, counted as ended when dropped.
pub(crate) struct Publishing;

impl Publishing {
  /// Records the thread, counts the start and waits the delay.
  pub(crate) fn start() -> Self {
    let name = std::thread::current().name().unwrap_or_default().to_owned();

    THREADS.lock().unwrap_or_else(PoisonError::into_inner).push(name);
    STARTED.fetch_add(1, Ordering::SeqCst);

    let delay = *DELAY.lock().unwrap_or_else(PoisonError::into_inner);
    std::thread::sleep(delay);

    Self
  }
}

impl Drop for Publishing {
  fn drop(&mut self) {
    FINISHED.fetch_add(1, Ordering::SeqCst);
  }
}
