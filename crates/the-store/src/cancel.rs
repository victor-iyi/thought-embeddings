//! Cooperative cancellation for long producers.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::StoreError;

// A producer that returns the `StoreError::Cancelled` from `check` (through `?`) makes `Store::get_or_create` return
// `Cancelled` itself; its staging is removed and its key lock released, so a rerun resumes from what was published.
/// A cheap, cloneable cancellation flag: a signal handler calls [`Cancel::cancel`], producers poll [`Cancel::check`].
#[derive(Clone, Debug, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
  /// A flag that is not cancelled.
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Requests cancellation. Every clone sees it.
  pub fn cancel(&self) {
    self.0.store(true, Ordering::Release);
  }

  /// Whether cancellation was requested.
  #[must_use]
  pub fn is_cancelled(&self) -> bool {
    self.0.load(Ordering::Acquire)
  }

  /// `Err(StoreError::Cancelled)` once cancellation was requested.
  ///
  /// # Errors
  ///
  /// [`StoreError::Cancelled`] once [`Cancel::cancel`] was called on this value or any clone.
  pub fn check(&self) -> Result<(), StoreError> {
    if self.is_cancelled() {
      Err(StoreError::Cancelled)
    } else {
      Ok(())
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_clone_sees_a_cancel() {
    let cancel = Cancel::new();
    let clone = cancel.clone();
    assert!(clone.check().is_ok());
    cancel.cancel();
    assert!(clone.is_cancelled());
    assert!(matches!(clone.check(), Err(StoreError::Cancelled)));
  }
}
