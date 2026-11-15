//! Cooperative cancellation for long producers.
//!
//! A [`Cancel`] is a shared flag: one side (a Ctrl-C handler, a CLI, a Python binding) calls [`Cancel::cancel`], and
//! the producer polls [`Cancel::check`] between units of work. Returning the error `check` gives makes
//! [`Store::get_or_create`](crate::Store::get_or_create) return [`StoreError::Cancelled`] itself, with nothing
//! published. The store's own long operations take one too: [`Store::verify_many`](crate::Store::verify_many) and
//! [`Store::gc_cancellable`](crate::Store::gc_cancellable) check it before each artifact.
//!
//! ```
//! use the_store::{Cancel, Determinism, Producer, Recipe, Store, StoreError};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//! let cancel = Cancel::new();
//! cancel.cancel();
//! let recipe = Recipe::new("demo.long", Producer::built_in("doc-example", "1"));
//! let result = store.get_or_create(&recipe, Determinism::Exact, |_dir| {
//!   cancel.check()?;
//!   Ok(())
//! });
//! assert!(matches!(result, Err(StoreError::Cancelled)));
//! assert!(!store.contains(&recipe.key()));
//! # Ok(())
//! # }
//! ```

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::StoreError;

// A producer that returns the `StoreError::Cancelled` from `check` (through `?`) makes `Store::get_or_create` return
// `Cancelled` itself; its staging is removed and its key lock released, so a rerun resumes from what was published.
/// A cheap, cloneable cancellation flag: a signal handler calls [`Cancel::cancel`], producers poll [`Cancel::check`].
///
/// Clones share one flag, and cancellation is permanent: there is no reset, so a flag cancelled once stays cancelled
/// for every clone.
///
/// # Examples
///
/// ```
/// let cancel = the_store::Cancel::new();
/// let handle = cancel.clone();
/// std::thread::spawn(move || handle.cancel()).join().expect("the thread runs");
/// assert!(cancel.is_cancelled());
/// ```
#[derive(Clone, Debug, Default)]
pub struct Cancel(
  /// The shared flag; `true` once cancelled.
  Arc<AtomicBool>,
);

impl Cancel {
  /// A new flag that is not cancelled.
  ///
  /// # Examples
  ///
  /// ```
  /// assert!(!the_store::Cancel::new().is_cancelled());
  /// ```
  #[must_use]
  pub fn new() -> Self {
    Self::default()
  }

  /// Requests cancellation. Every clone sees it; calling it again does nothing more.
  pub fn cancel(&self) {
    self.0.store(true, Ordering::Release);
  }

  /// Whether cancellation was requested on this value or any clone.
  #[must_use]
  pub fn is_cancelled(&self) -> bool {
    self.0.load(Ordering::Acquire)
  }

  /// `Ok(())` until cancellation is requested, then [`StoreError::Cancelled`]: made for `?` in a producer.
  ///
  /// # Errors
  ///
  /// [`StoreError::Cancelled`] once [`Cancel::cancel`] was called on this value or any clone.
  ///
  /// # Examples
  ///
  /// ```
  /// let cancel = the_store::Cancel::new();
  /// assert!(cancel.check().is_ok());
  /// cancel.cancel();
  /// assert!(matches!(cancel.check(), Err(the_store::StoreError::Cancelled)));
  /// ```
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

  #[test]
  fn a_cancel_from_another_thread_is_seen_and_stays_set() {
    let cancel = Cancel::new();
    let remote = cancel.clone();

    std::thread::scope(|scope| {
      scope.spawn(|| remote.cancel());
    });

    assert!(cancel.is_cancelled());

    cancel.cancel();
    assert!(cancel.is_cancelled(), "a second cancel does not toggle it back");
  }

  #[test]
  fn separate_flags_are_independent() {
    let one = Cancel::new();
    let other = Cancel::default();
    one.cancel();

    assert!(!other.is_cancelled());
  }
}
