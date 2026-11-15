//! What a running unit polls for cancellation and reports its progress to.

use the_store::Cancel;

use crate::error::IngestError;

/// What a unit's work may report while it runs: the run's cancellation flag and a progress callback.
///
/// The engine hands one to every [`Native::parse`](super::Native::parse) and
/// [`Adapter::lower`](super::Adapter::lower) call.
///
/// # Examples
///
/// ```
/// use std::sync::atomic::{AtomicU64, Ordering};
///
/// use the_adapter::{IngestError, Job};
/// use the_store::Cancel;
///
/// let cancel = Cancel::new();
/// let consumed = AtomicU64::new(0);
/// let progress = |bytes| consumed.store(bytes, Ordering::Relaxed);
/// let job = Job::new(&cancel, &progress);
///
/// job.progress(4096);
/// assert_eq!(consumed.load(Ordering::Relaxed), 4096);
/// assert!(job.check().is_ok());
///
/// cancel.cancel();
/// assert!(matches!(job.check(), Err(IngestError::Cancelled)));
/// ```
pub struct Job<'a> {
  /// The run's cancellation flag, shared by every unit of the run.
  cancel: &'a Cancel,
  /// Receives the bytes of the unit's source consumed so far (a running total, not an increment).
  ///
  /// Shared, since the store runs a producer on a thread of its own.
  progress: &'a (dyn Fn(u64) + Sync),
}

impl<'a> Job<'a> {
  /// A job polling `cancel` and reporting to `progress`: what the engine hands each unit.
  ///
  /// # Arguments
  ///
  /// * `cancel` - The run's cancellation flag; [`Job::check`] fails once any clone of it is cancelled.
  /// * `progress` - Called by [`Job::progress`] with the running total of source bytes consumed.
  #[must_use]
  pub fn new(cancel: &'a Cancel, progress: &'a (dyn Fn(u64) + Sync)) -> Self {
    Self { cancel, progress }
  }

  /// Fails with [`IngestError::Cancelled`] once the run is cancelled; call it at least once per second of work.
  ///
  /// # Errors
  ///
  /// [`IngestError::Cancelled`] if the run was cancelled.
  pub fn check(&self) -> Result<(), IngestError> {
    if self.cancel.is_cancelled() {
      return Err(IngestError::Cancelled);
    }

    Ok(())
  }

  /// The run's cancellation flag, for code that polls it itself (a reader taking a [`Cancel`], say).
  #[must_use]
  pub fn cancel(&self) -> &Cancel {
    self.cancel
  }

  /// Reports that `bytes` of the unit's source have been consumed so far.
  ///
  /// # Arguments
  ///
  /// * `bytes` - The running total of source bytes consumed, from 0 to the unit's [`Unit::bytes`](super::Unit::bytes).
  pub fn progress(&self, bytes: u64) {
    (self.progress)(bytes);
  }
}
