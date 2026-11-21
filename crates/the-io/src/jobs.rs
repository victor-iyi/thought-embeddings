//! The work in flight that [`shutdown`] waits for: every [`block_on`](crate::block_on) task and every
//! [`compute`](crate::compute) or [`blocking`](crate::blocking) job.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// The count of work in flight, and the process it belongs to.
struct Count {
  /// The process; 0 before first use. A forked child starts from zero: the parent's work is not there.
  pid: u32,
  /// Work started and not yet ended.
  jobs: usize,
}

/// The work in flight in this process.
static COUNT: Mutex<Count> = Mutex::new(Count { pid: 0, jobs: 0 });

/// Signalled whenever a piece of work ends.
static ENDED: Condvar = Condvar::new();

/// The count of process `pid`, reset first in a forked child.
fn count_at(pid: u32) -> MutexGuard<'static, Count> {
  let mut count = COUNT.lock().unwrap_or_else(PoisonError::into_inner);

  if count.pid != pid {
    count.pid = pid;
    count.jobs = 0;
  }

  count
}

/// One piece of work in flight: counted when made, uncounted when dropped.
pub(crate) struct Job {
  /// The process it was counted in: dropped in another (a forked child), it uncounts nothing.
  pid: u32,
}

impl Job {
  /// Counts a new piece of work.
  pub(crate) fn start() -> Self {
    let pid = std::process::id();
    count_at(pid).jobs += 1;

    Self { pid }
  }
}

impl Drop for Job {
  fn drop(&mut self) {
    if self.pid != std::process::id() {
      return;
    }

    let mut count = count_at(self.pid);
    count.jobs = count.jobs.saturating_sub(1);
    drop(count);

    ENDED.notify_all();
  }
}

/// What [`shutdown`] saw: whether the work in flight ended within its limit, and how much was left if not.
///
/// # Examples
///
/// ```
/// let seen = the_io::shutdown(std::time::Duration::from_secs(5));
/// assert_eq!(seen, the_io::Shutdown { finished: true, jobs_left: 0 });
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shutdown {
  /// Every piece of work ended within the limit.
  pub finished: bool,
  /// The pieces still in flight at the limit; 0 when finished.
  pub jobs_left: usize,
}

/// Waits up to `limit` for the work in flight to end: [`block_on`](crate::block_on) tasks and
/// [`compute`](crate::compute) and [`blocking`](crate::blocking) jobs.
///
/// Tasks spawned straight on [`runtime`](crate::runtime) are not counted: every key lock and staging directory lives
/// in a counted job. It closes nothing, and later calls keep working. Past `limit` it logs one warning. It blocks the
/// calling thread, so call it from a host's thread at exit, never on the runtime.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
///
/// let cancel = the_store::Cancel::new();
/// let job = the_io::blocking(the_store::io::Lane::Leaf, &cancel, |_| 1);
///
/// assert_eq!(the_io::block_on(job, &cancel)??, 1);
/// assert!(the_io::shutdown(Duration::from_secs(5)).finished);
/// # Ok::<(), the_io::IoError>(())
/// ```
#[must_use]
pub fn shutdown(limit: Duration) -> Shutdown {
  let count = count_at(std::process::id());
  let (count, _) = ENDED
    .wait_timeout_while(count, limit, |count| count.jobs > 0)
    .unwrap_or_else(PoisonError::into_inner);
  let jobs_left = count.jobs;
  drop(count);

  if jobs_left > 0 {
    tracing::warn!(
      jobs_left,
      limit_ms = limit.as_millis(),
      "work still in flight at the shutdown limit"
    );
  }

  Shutdown {
    finished: jobs_left == 0,
    jobs_left,
  }
}
