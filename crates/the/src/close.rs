//! `close`: the one order every host ends its work in.

use std::time::{Duration, Instant};

use the_io::Shutdown;
use the_store::{Cancel, Flushed, Store, StoreError};

/// What [`close`] did, in its order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Closed {
  /// The root `Cancel` had fired: the host was interrupted.
  pub interrupted: bool,
  /// The publisher's flush, or `None` when the limit passed before it finished (the uploads keep running).
  pub flushed: Option<Flushed>,
  /// What [`the_io::shutdown`] reported with the rest of the limit.
  pub shutdown: Shutdown,
}

/// Ends a host's work in the one order every host uses: note the root cancel, flush the publisher, wait for the-io.
///
/// 1. `cancel` is the host's root: its interrupt handler fires it, and `close` only records whether it had. Nothing
///    is fired here.
/// 2. The publisher's uploads are flushed on a `Cancel` of `close`'s own, never the root, so an interrupted host
///    still delivers what its store queued. A flush the limit cuts off is reported as `flushed: None` and warned
///    about; the uploads keep running.
/// 3. [`the_io::shutdown`] waits for the jobs in flight with what the flush left of `limit`: one budget for both.
/// 4. A failed upload is returned last, so the shutdown has run by then.
///
/// With no `store`, nothing is flushed. A run's own uploader is drained by the run, not here. It may be called more
/// than once in a process (once per store): the shutdown closes nothing, so a later call finds no job left. It blocks,
/// so call it from a host's thread, never from async code.
///
/// # Errors
///
/// [`StoreError::Publisher`] for an upload that failed since the last flush; the shutdown has run by then.
///
/// # Examples
///
/// ```
/// use std::time::Duration;
///
/// let root = the::store::Cancel::new();
/// let closed = the::close(None, &root, Duration::from_secs(5))?;
///
/// assert!(!closed.interrupted);
/// assert!(closed.shutdown.finished);
/// # Ok::<(), the::store::StoreError>(())
/// ```
pub fn close(store: Option<&Store>, cancel: &Cancel, limit: Duration) -> Result<Closed, StoreError> {
  close_with(
    cancel.is_cancelled(),
    limit,
    |flush| store.map_or_else(|| Ok(Flushed::default()), |store| store.flush_uploads(flush)),
    the_io::shutdown,
  )
}

/// [`close`] with its two steps given, so a test sees their order and gives each a stand-in.
fn close_with(
  interrupted: bool,
  limit: Duration,
  flush: impl FnOnce(&Cancel) -> Result<Flushed, StoreError>,
  shutdown: impl FnOnce(Duration) -> Shutdown,
) -> Result<Closed, StoreError> {
  let started = Instant::now();
  let flush_cancel = Cancel::new();
  let finished = Cancel::new();

  // The deadline thread sleeps on `finished`, so it ends the moment the flush does; no polling.
  let flushed = std::thread::scope(|scope| {
    scope.spawn(|| {
      if !finished.wait_timeout(limit) {
        flush_cancel.cancel();
      }
    });

    let flushed = flush(&flush_cancel);
    finished.cancel();

    flushed
  });

  let (flushed, failure) = match flushed {
    Ok(flushed) => (Some(flushed), None),
    Err(StoreError::Cancelled) if flush_cancel.is_cancelled() => {
      tracing::warn!(
        limit_ms = limit.as_millis(),
        "`the store push` queue not empty at the exit limit; the uploads keep running"
      );

      (None, None)
    }
    Err(error) => (None, Some(error)),
  };

  let shutdown = shutdown(limit.saturating_sub(started.elapsed()));

  match failure {
    Some(error) => Err(error),
    None => Ok(Closed {
      interrupted,
      flushed,
      shutdown,
    }),
  }
}

#[cfg(test)]
mod tests;
