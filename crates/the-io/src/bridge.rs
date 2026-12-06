//! [`compute`] and [`blocking`]: async code hands work to a rayon pool or to one of the store's file lanes, and
//! awaits its value.

use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use rayon::ThreadPool;
use the_store::io::{Lane, try_pool};
use the_store::{Cancel, CancelGuard};
use tokio::sync::oneshot;

use crate::IoError;
use crate::error::panicked;
use crate::jobs::Job;
use crate::runtime::forked;

/// A started job's answer, and the guard that cancels the job when its future is dropped.
type Started<T> = Result<(oneshot::Receiver<Result<T, IoError>>, CancelGuard), IoError>;

/// Runs `work` on a rayon pool (`pool`, else the global one) and resolves to its value.
///
/// `work` gets a child of `cancel`; dropping the future fires it. Once started, the future waits for `work` to
/// return, whatever `cancel` does: `work` checks its cancel and owns its error. An already cancelled `cancel`
/// starts nothing.
///
/// # Errors
///
/// The future resolves to [`IoError::Cancelled`] if `cancel` had fired, [`IoError::Panicked`] if `work` panics,
/// [`IoError::Forked`] when the global pool is asked for in a forked child, and [`IoError::Closed`] if the job was
/// dropped unrun.
///
/// # Examples
///
/// ```
/// use rayon::prelude::*;
///
/// let cancel = the_store::Cancel::new();
/// let sum = the_io::compute(None, &cancel, |_| (1..=100_u64).into_par_iter().sum::<u64>());
///
/// assert_eq!(the_io::block_on(sum, &cancel)??, 5050);
/// # Ok::<(), the_io::IoError>(())
/// ```
pub fn compute<T, W>(
  pool: Option<&Arc<ThreadPool>>,
  cancel: &Cancel,
  work: W,
) -> impl Future<Output = Result<T, IoError>> + Send + 'static
where
  W: FnOnce(&Cancel) -> T + Send + 'static,
  T: Send + 'static,
{
  compute_at(std::process::id(), pool, cancel, work)
}

/// [`compute`] as if this process were `pid`.
pub(crate) fn compute_at<T, W>(
  pid: u32,
  pool: Option<&Arc<ThreadPool>>,
  cancel: &Cancel,
  work: W,
) -> impl Future<Output = Result<T, IoError>> + Send + 'static
where
  W: FnOnce(&Cancel) -> T + Send + 'static,
  T: Send + 'static,
{
  let started = match pool {
    Some(pool) => start(cancel, work, |job| pool.spawn(job)),
    None if forked(pid) => Err(IoError::Forked),
    None => start(cancel, work, rayon::spawn),
  };

  finish(started)
}

/// Runs `work` on the store's `lane` and resolves to its value: file work, off the runtime.
///
/// It behaves as [`compute`] does, on the lane's pool, which a forked child builds again.
///
/// # Errors
///
/// The future resolves to [`IoError::Cancelled`] if `cancel` had fired, [`IoError::Panicked`] if `work` panics,
/// [`IoError::Runtime`] if the lane cannot start, and [`IoError::Closed`] if the job was dropped unrun.
///
/// # Examples
///
/// ```
/// use the_store::io::Lane;
///
/// let cancel = the_store::Cancel::new();
/// let dir = tempfile::tempdir()?;
/// let path = dir.path().join("note.txt");
/// let write = the_io::blocking(Lane::Leaf, &cancel, move |_| std::fs::write(path, "hello"));
///
/// the_io::block_on(write, &cancel)???;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn blocking<T, W>(lane: Lane, cancel: &Cancel, work: W) -> impl Future<Output = Result<T, IoError>> + Send + 'static
where
  W: FnOnce(&Cancel) -> T + Send + 'static,
  T: Send + 'static,
{
  let started = match try_pool(lane) {
    Ok(pool) => start(cancel, work, |job| pool.spawn(job)),
    Err(error) => Err(IoError::Runtime(error)),
  };

  finish(started)
}

/// Counts and hands `work` to `spawn`, under a child of `cancel`; nothing when `cancel` already fired.
fn start<T, W>(cancel: &Cancel, work: W, spawn: impl FnOnce(Box<dyn FnOnce() + Send>)) -> Started<T>
where
  W: FnOnce(&Cancel) -> T + Send + 'static,
  T: Send + 'static,
{
  if cancel.is_cancelled() {
    return Err(IoError::Cancelled);
  }

  let child = cancel.child();
  let guard = child.guard();
  let (sender, receiver) = oneshot::channel();
  let job = Job::start();

  spawn(Box::new(move || {
    let result = catch_unwind(AssertUnwindSafe(|| work(&child))).map_err(|payload| panicked(&*payload));

    // Nobody waits when the future was dropped; the value goes with the job.
    drop(sender.send(result));
    drop(job);
  }));

  Ok((receiver, guard))
}

/// Waits for a started job; dropping the future fires the job's cancel.
async fn finish<T: Send + 'static>(started: Started<T>) -> Result<T, IoError> {
  let (receiver, guard) = started?;
  let result = receiver.await.unwrap_or(Err(IoError::Closed));

  // The job has ended, so firing its cancel now reaches nobody.
  drop(guard);

  result
}

#[cfg(test)]
mod tests;
