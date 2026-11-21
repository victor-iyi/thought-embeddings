//! [`block_on`]: a blocking thread waits for a future run on the runtime, and a cancel ends the wait.

use std::future::Future;
use std::panic::AssertUnwindSafe;

use futures_util::FutureExt as _;
use the_store::Cancel;
use tokio::sync::oneshot;

use crate::error::{ASYNC_FORM, panicked};
use crate::jobs::Job;
use crate::{IoError, try_runtime};

/// Runs `future` on the runtime and blocks this thread until it ends or `cancel` fires.
///
/// A cancel drops the future on the runtime, so [`IoError::Cancelled`] comes whether or not the future ever checks.
/// It refuses where waiting could deadlock or stall: on a runtime thread ([`IoError::SyncInsideRuntime`]) and on any
/// rayon worker ([`IoError::SyncOnWorker`]); both name the async form to use instead. A thread of a caller's own
/// tokio runtime is allowed, and blocks.
///
/// # Errors
///
/// [`IoError::SyncInsideRuntime`], [`IoError::SyncOnWorker`] as above; [`IoError::Cancelled`] once `cancel` fires;
/// [`IoError::Panicked`] if the future panics; [`IoError::Runtime`] if the runtime cannot start;
/// [`IoError::Closed`] if the runtime dropped the task.
///
/// # Examples
///
/// ```
/// let cancel = the_store::Cancel::new();
///
/// assert_eq!(the_io::block_on(async { 6 * 7 }, &cancel)?, 42);
/// # Ok::<(), the_io::IoError>(())
/// ```
pub fn block_on<F>(future: F, cancel: &Cancel) -> Result<F::Output, IoError>
where
  F: Future + Send + 'static,
  F::Output: Send,
{
  if the_store::io::on_runtime() {
    return Err(IoError::SyncInsideRuntime {
      use_instead: ASYNC_FORM,
    });
  }

  if rayon::current_thread_index().is_some() {
    return Err(IoError::SyncOnWorker {
      use_instead: ASYNC_FORM,
    });
  }

  let runtime = try_runtime()?;
  let (sender, receiver) = oneshot::channel();
  let cancel = cancel.clone();
  let job = Job::start();

  runtime.spawn(async move {
    let result = tokio::select! {
      biased;
      () = cancel.cancelled() => Err(IoError::Cancelled),
      out = AssertUnwindSafe(future).catch_unwind() => out.map_err(|payload| panicked(&*payload)),
    };

    // The future is dropped by now, so a cancelled one is gone before the caller hears of it. A caller that left
    // takes nothing, so a failed send loses nothing.
    let _ = sender.send(result);
    drop(job);
  });

  // A task the runtime dropped before it sent drops the sender, which ends the wait.
  the_store::wait::park_on(receiver).unwrap_or(Err(IoError::Closed))
}

#[cfg(test)]
mod tests;
