//! [`spawned`]: an async call's work as a task of the runtime, under a child cancel, with its drop behaviour named;
//! [`Task`], the guard that carries out that behaviour.
//!
//! # Examples
//!
//! Shown in use by the examples of [`spawned`], [`Task`] and [`OnDrop`].

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use the_store::Cancel;
use tokio::task::{JoinError, JoinHandle};

use crate::{IoError, try_runtime};

/// What becomes of a [`spawned`] task when the future waiting for it is dropped.
///
/// Either way the task's child cancel fires first, so work that checks it stops at its next check, and an aborted
/// task that cleans up on drop sees it fired.
///
/// # Examples
///
/// ```
/// use the_io::OnDrop;
///
/// assert_ne!(OnDrop::Abort, OnDrop::RunOn);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnDrop {
  /// The task is aborted: it is dropped at its next await, and nothing after that await runs.
  ///
  /// # Examples
  ///
  /// Shown in use by [`spawned`]'s example.
  Abort,
  /// The task runs on, unseen, to its own end: work that cleans up after a cancel gets to finish it.
  ///
  /// # Examples
  ///
  /// Shown in use by [`Task::new`]'s example.
  RunOn,
}

/// A task of the runtime, awaited as its [`JoinHandle`], whose drop does what its [`OnDrop`] says.
///
/// [`OnDrop::Abort`] aborts the task when this is dropped, so a caller that stops waiting (a dropped future, an early
/// return, a panic) never leaves the task running unseen; [`OnDrop::RunOn`] leaves it to its own end. Aborting a task
/// that has already ended does nothing.
///
/// # Examples
///
/// ```
/// use the_io::{OnDrop, Task};
///
/// let cancel = the_store::Cancel::new();
/// let runtime = the_io::try_runtime()?;
/// let tasks: Vec<Task<usize>> = (0..3)
///   .map(|i| Task::new(runtime.spawn(async move { i * 2 }), OnDrop::Abort))
///   .collect();
///
/// let doubled = async move {
///   let mut values = Vec::with_capacity(tasks.len());
///
///   for task in tasks {
///     values.push(task.await.map_err(|_| the_io::IoError::Closed)?);
///   }
///
///   Ok::<_, the_io::IoError>(values)
/// };
///
/// assert_eq!(the_io::block_on(doubled, &cancel)??, [0, 2, 4]);
/// # Ok::<(), the_io::IoError>(())
/// ```
#[derive(Debug)]
#[must_use = "a dropped `OnDrop::Abort` task is aborted at once"]
pub struct Task<T> {
  /// The task.
  ///
  /// # Examples
  ///
  /// Shown in use by [`Task::new`]'s example, which awaits it.
  handle: JoinHandle<T>,
  /// What a drop does to it.
  ///
  /// # Examples
  ///
  /// Shown in use by the test `a_dropped_call_aborts_its_task`.
  on_drop: OnDrop,
}

impl<T> Task<T> {
  /// Guards `handle`, a task already spawned, with `on_drop`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_io::{OnDrop, Task};
  ///
  /// let cancel = the_store::Cancel::new();
  /// let task = Task::new(the_io::try_runtime()?.spawn(async { 6 * 7 }), OnDrop::RunOn);
  ///
  /// assert_eq!(the_io::block_on(task, &cancel)?.map_err(|_| the_io::IoError::Closed)?, 42);
  /// # Ok::<(), the_io::IoError>(())
  /// ```
  pub const fn new(handle: JoinHandle<T>, on_drop: OnDrop) -> Self {
    Self { handle, on_drop }
  }
}

impl<T> Future for Task<T> {
  type Output = Result<T, JoinError>;

  fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
    Pin::new(&mut self.handle).poll(context)
  }
}

impl<T> Drop for Task<T> {
  fn drop(&mut self) {
    if self.on_drop == OnDrop::Abort {
      self.handle.abort();
    }
  }
}

/// Runs `work(child)` as a task of the runtime, where `child` is a child of `cancel`, and waits for its value.
///
/// It returns as soon as `cancel` fires, ahead of a value that is ready at the same time. Dropping the returned
/// future fires `child`, then does to the task what `on_drop` says. Every failure of the bridge itself comes as an
/// [`IoError`] that `failed` turns into the caller's own error: [`IoError::Cancelled`] for a cancel (before the task
/// starts, while it runs, or a task the runtime cancelled), [`IoError::Panicked`] carrying `what` for a panic, and
/// [`IoError::Runtime`] for a runtime that cannot start.
///
/// # Errors
///
/// What `work` returns; otherwise `failed`'s mapping of [`IoError::Cancelled`] once `cancel` fires,
/// [`IoError::Panicked`] if the task panicked, or [`IoError::Runtime`] if the runtime cannot start.
///
/// # Examples
///
/// ```
/// use the_io::{IoError, OnDrop, spawned};
/// use the_store::Cancel;
///
/// let cancel = Cancel::new();
/// let call = {
///   let cancel = cancel.clone();
///
///   async move {
///     spawned(&cancel, OnDrop::Abort, "a doubling task panicked", |error| error, |child| async move {
///       child.check().map_err(|_| IoError::Cancelled)?;
///
///       Ok(21 * 2)
///     })
///     .await
///   }
/// };
///
/// assert_eq!(the_io::block_on(call, &cancel)??, 42);
/// # Ok::<(), IoError>(())
/// ```
pub async fn spawned<T, E, Fut>(
  cancel: &Cancel,
  on_drop: OnDrop,
  what: &'static str,
  failed: impl FnOnce(IoError) -> E,
  work: impl FnOnce(Cancel) -> Fut,
) -> Result<T, E>
where
  Fut: Future<Output = Result<T, E>> + Send + 'static,
  T: Send + 'static,
  E: Send + 'static,
{
  if cancel.is_cancelled() {
    return Err(failed(IoError::Cancelled));
  }

  let runtime = match try_runtime() {
    Ok(runtime) => runtime,
    Err(error) => return Err(failed(error)),
  };

  let child = cancel.child();
  let mut task = Task::new(runtime.spawn(work(child.clone())), on_drop);

  // Declared after the task, so it drops first on every path: a dropped call fires the child cancel, then aborts or
  // leaves the task.
  let guard = child.guard();

  let outcome = tokio::select! {
    biased;
    () = cancel.cancelled() => Err(failed(IoError::Cancelled)),
    joined = &mut task => joined.unwrap_or_else(|error| Err(failed(IoError::joined(&error, what)))),
  };

  drop(guard);

  outcome
}

#[cfg(test)]
mod tests;
