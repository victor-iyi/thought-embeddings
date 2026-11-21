//! The one tokio runtime of a process: built on first use, built again in a forked child, never dropped.

use std::ops::RangeInclusive;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use the_store::io::{PerProcess, knob, mark_runtime_thread};
use tokio::runtime::{Builder, Runtime};

use crate::IoError;

/// The runtime's worker threads unless `THE_IO_WORKERS` says otherwise: sockets and timers need few.
pub(crate) const WORKERS: usize = 2;

/// The bounds `THE_IO_WORKERS` is clamped to.
pub(crate) const WORKER_BOUNDS: RangeInclusive<usize> = 1..=8;

// Nothing runs file work on tokio's blocking pool; the only blocking calls left to it are DNS lookups.
/// The threads of the runtime's blocking pool.
const BLOCKING_THREADS: usize = 8;

/// The runtime of this process.
static RUNTIME: PerProcess<Runtime> = PerProcess::new();

/// How many times this process built [`RUNTIME`].
static BUILT: AtomicUsize = AtomicUsize::new(0);

/// The process that first used this crate.
static FIRST_PID: OnceLock<u32> = OnceLock::new();

/// The runtime's workers when `THE_IO_WORKERS` holds `value`.
pub(crate) fn workers_from(value: Option<std::ffi::OsString>) -> usize {
  knob("THE_IO_WORKERS", value, WORKERS, WORKER_BOUNDS)
}

/// The runtime's workers in this process.
pub(crate) fn workers() -> usize {
  workers_from(the_store::env_var("THE_IO_WORKERS"))
}

/// Whether this process, standing as `pid`, is a forked child of the process that first used this crate.
///
/// The first call records `pid`. A child of a process that never used this crate cannot be told apart.
pub(crate) fn forked(pid: u32) -> bool {
  *FIRST_PID.get_or_init(|| pid) != pid
}

/// The runtime of this process, built on first use.
///
/// # Panics
///
/// If the operating system refuses the runtime's threads; [`try_runtime`] returns that as an error.
///
/// # Examples
///
/// ```
/// let answer = the_io::runtime().spawn(async { 6 * 7 });
/// assert_eq!(the_io::block_on(answer, &the_store::Cancel::new())?.ok(), Some(42));
/// # Ok::<(), the_io::IoError>(())
/// ```
#[must_use]
pub fn runtime() -> &'static Runtime {
  match try_runtime() {
    Ok(runtime) => runtime,
    Err(error) => panic!("the async runtime cannot start: {error}"),
  }
}

/// The runtime of this process, built on first use (and built again in a forked child).
///
/// Its threads are named `the-io` and are marked, so the store's blocking calls panic there in debug builds.
///
/// # Errors
///
/// [`IoError::Runtime`] if the operating system refuses its threads.
///
/// # Examples
///
/// ```
/// let runtime = the_io::try_runtime()?;
/// assert!(std::ptr::eq(runtime, the_io::runtime()), "one runtime per process");
/// # Ok::<(), the_io::IoError>(())
/// ```
pub fn try_runtime() -> Result<&'static Runtime, IoError> {
  runtime_in(&RUNTIME, std::process::id(), || {
    BUILT.fetch_add(1, Ordering::SeqCst);
  })
}

/// The runtime held by `cell` for process `pid`, built with this process's workers; `built` runs on each build.
///
/// # Errors
///
/// [`IoError::Runtime`] if the operating system refuses its threads.
pub(crate) fn runtime_in(
  cell: &'static PerProcess<Runtime>,
  pid: u32,
  built: impl FnOnce(),
) -> Result<&'static Runtime, IoError> {
  // The first use records this process, so a forked child can later tell.
  let _ = forked(pid);

  cell
    .get_at(pid, || {
      #[expect(clippy::disallowed_methods, reason = "this is the one runtime of the process")]
      let runtime = Builder::new_multi_thread()
        .worker_threads(workers())
        .max_blocking_threads(BLOCKING_THREADS)
        .enable_all()
        .thread_name("the-io")
        .on_thread_start(mark_runtime_thread)
        .build();

      if runtime.is_ok() {
        built();
      }

      runtime
    })
    .map_err(IoError::Runtime)
}

/// How many runtimes this process built: 1 once it used one, whatever it did.
///
/// # Examples
///
/// ```
/// let _ = the_io::runtime();
/// assert_eq!(the_io::runtimes_built(), 1);
/// ```
#[doc(hidden)]
#[must_use]
pub fn runtimes_built() -> usize {
  BUILT.load(Ordering::SeqCst)
}

#[cfg(test)]
mod tests;
