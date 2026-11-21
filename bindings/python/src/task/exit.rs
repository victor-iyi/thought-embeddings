//! The exit hook, and the training jobs it stops and waits for.

use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};
use std::time::{Duration, Instant};

use pyo3::prelude::*;
use the::store::{Cancel, Store};

use super::EXIT_LIMIT;
use super::completer::start_completer;
use super::process::{Process, lock, process};
use crate::logging::drain;
use crate::runs::job::Job;

/// Registers the exit hook, once per process.
///
/// # Errors
///
/// Whatever `atexit.register` raises.
pub(super) fn hook_exit(py: Python<'_>, process: &'static Process) -> PyResult<()> {
  if process.hooked.swap(true, Ordering::SeqCst) {
    return Ok(());
  }

  let registered =
    wrap_pyfunction!(at_exit, py).and_then(|hook| py.import("atexit")?.call_method1("register", (hook,)).map(|_| ()));

  if registered.is_err() {
    process.hooked.store(false, Ordering::SeqCst);
  }

  registered
}

/// Watches a training job: the completer forwards its queued records, and the exit hook stops it, waits for it and
/// flushes the store it publishes from.
pub(crate) fn watch_job(py: Python<'_>, job: &Arc<Job>, store: &Store) {
  let process = process();

  {
    let mut watched = lock(&process.watched);

    watched.jobs.retain(|job| !job.has_ended());
    watched.jobs.push(Arc::clone(job));

    if !watched.stores.iter().any(|kept| kept.root() == store.root()) {
      watched.stores.push(store.clone());
    }
  }

  if let Err(error) = start_completer(process).and_then(|()| hook_exit(py, process)) {
    error.write_unraisable(py, None);
  }
}

/// What is left of `limit` since `started`.
fn left(started: Instant, limit: Duration) -> Duration {
  limit.saturating_sub(started.elapsed())
}

/// The exit hook: stops live Tasks and watched jobs, waits for them up to [`EXIT_LIMIT`], then closes.
///
/// Every wait releases the interpreter, so the completer can deliver meanwhile. A failed upload is logged, never
/// raised.
#[pyfunction]
pub(super) fn at_exit(py: Python<'_>) {
  let process = process();

  if process.closed.swap(true, Ordering::SeqCst) {
    return;
  }

  let started = Instant::now();
  let cancels: Vec<Cancel> = lock(&process.live).values().map(|live| live.cancel.clone()).collect();
  let (jobs, stores) = {
    let watched = lock(&process.watched);
    let jobs: Vec<Arc<Job>> = watched.jobs.iter().filter(|job| !job.has_ended()).cloned().collect();

    (jobs, watched.stores.clone())
  };

  let root = Cancel::new();

  if !cancels.is_empty() || !jobs.is_empty() {
    root.cancel();
  }

  for cancel in &cancels {
    cancel.cancel();
  }

  for job in &jobs {
    job.stop();
  }

  py.detach(|| {
    let mut live = lock(&process.live);

    while !live.is_empty() && !left(started, EXIT_LIMIT).is_zero() {
      live = process
        .emptied
        .wait_timeout(live, left(started, EXIT_LIMIT))
        .unwrap_or_else(PoisonError::into_inner)
        .0;
    }
  });

  for job in &jobs {
    let rest = left(started, EXIT_LIMIT);

    if rest.is_zero() {
      break;
    }

    // An interrupt during the wait ends it; the close below still runs.
    let _ = job.wait_ended(py, Some(rest));
  }

  let closed = py.detach(|| {
    if stores.is_empty() {
      return vec![the::close(None, &root, left(started, EXIT_LIMIT))];
    }

    stores
      .iter()
      .map(|store| the::close(Some(store), &root, left(started, EXIT_LIMIT)))
      .collect::<Vec<_>>()
  });

  for result in closed {
    if let Err(error) = result {
      tracing::error!(
        target: "the_py::task",
        %error,
        "an upload to the remote tier failed at exit; `the store push` sends what the tier lacks"
      );
    }
  }

  drain(py);
}
