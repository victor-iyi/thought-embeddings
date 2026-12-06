//! Cooperative cancellation for long producers, with waits that a cancel ends at once.
//!
//! A [`Cancel`] is a shared flag: one side (an interrupt thread, a CLI, a Python binding) calls [`Cancel::cancel`],
//! and the producer polls [`Cancel::check`] between units of work. Returning the error `check` gives makes
//! [`Store::get_or_create`](crate::Store::get_or_create) return [`StoreError::Cancelled`] itself, with nothing
//! published. The store's own long operations take one too: [`Store::verify_many`](crate::Store::verify_many) and
//! [`Store::gc_cancellable`](crate::Store::gc_cancellable) check it before each artifact.
//!
//! A cancel also wakes whoever waits for it: a thread in [`Cancel::wait`] or [`Cancel::wait_timeout`], a task
//! awaiting [`Cancel::cancelled`], and every [`Cancel::child`]. [`Cancel::guard`] cancels when a scope ends.
//! [`Cancel::cancel`] takes a mutex, so it is called from an ordinary thread, never inside a raw signal handler.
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

use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, Weak};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

use crate::error::StoreError;
use crate::wait::{Slot, Waiters, lock};

// A producer that returns the `StoreError::Cancelled` from `check` (through `?`) makes `Store::get_or_create` return
// `Cancelled` itself; its staging is removed and its key lock released, so a rerun resumes from what was published.
/// A cheap, cloneable cancellation flag: an interrupt thread calls [`Cancel::cancel`], producers poll
/// [`Cancel::check`].
///
/// Clones share one flag, and cancellation is permanent: there is no reset, so a flag cancelled once stays cancelled
/// for every clone. A cancel wakes every thread in [`Cancel::wait`], every [`Cancelled`] future and every
/// [`Cancel::child`] at once.
///
/// # Examples
///
/// ```
/// let cancel = the_store::Cancel::new();
/// let handle = cancel.clone();
/// std::thread::spawn(move || handle.cancel()).join().expect("the thread runs");
/// assert!(cancel.is_cancelled());
/// ```
#[derive(Clone)]
pub struct Cancel(
  /// The state every clone shares.
  Arc<Inner>,
);

/// The shared state of a [`Cancel`] and its clones.
struct Inner {
  /// `true` once cancelled; read with one load and no lock.
  flag: AtomicBool,
  /// The registrations a cancel wakes: wakers of [`Cancelled`] futures and children.
  waiters: Mutex<Waiters<Entry>>,
  /// Wakes the threads in [`Cancel::wait`] and [`Cancel::wait_timeout`]; paired with `waiters`.
  woken: Condvar,
  /// For a child: the parent, held alive, and the child's slot in the parent's `waiters`.
  parent: Option<(Arc<Inner>, Slot)>,
}

/// One registration in a [`Cancel`]'s waiter slab.
enum Entry {
  /// The waker of a pending [`Cancelled`].
  Waker(Waker),
  /// A child, held weakly so that dropping its last clone frees it.
  Child(Weak<Inner>),
}

impl Inner {
  /// A state with no parent, cancelled or not.
  const fn root(cancelled: bool) -> Self {
    Self {
      flag: AtomicBool::new(cancelled),
      waiters: Mutex::new(Waiters::new()),
      woken: Condvar::new(),
      parent: None,
    }
  }

  /// Whether this state was cancelled.
  fn is_cancelled(&self) -> bool {
    self.flag.load(Ordering::Acquire)
  }

  /// Cancels this state and, through a work list rather than recursion, every live descendant.
  fn fire(&self) {
    let mut children = Vec::new();
    self.trip(&mut children);

    while let Some(child) = children.pop() {
      child.trip(&mut children);
    }
  }

  /// Sets the flag; on the first call, drains the waiters and wakes them with no lock held, and adds the live
  /// children to `children`.
  fn trip(&self, children: &mut Vec<Arc<Self>>) {
    if self.flag.swap(true, Ordering::AcqRel) {
      return;
    }

    // The flag is set before the lock is taken, and every registration reads the flag under the lock: so each one
    // is either drained here or sees the flag and never registers.
    let drained = {
      let mut waiters = lock(&self.waiters);
      let drained = waiters.drain();
      self.woken.notify_all();

      drained
    };

    for entry in drained {
      match entry {
        Entry::Waker(waker) => waker.wake(),
        Entry::Child(child) => children.extend(child.upgrade()),
      }
    }
  }
}

impl Drop for Inner {
  // Each state in a chain of children is unlinked in this one loop: a parent whose last strong count is the child's
  // has its own link taken out first, so its drop finds nothing to unlink and no drop recurses.
  fn drop(&mut self) {
    let mut link = self.parent.take();

    while let Some((parent, slot)) = link {
      let removed = lock(&parent.waiters).remove(slot);
      drop(removed);

      link = Arc::into_inner(parent).and_then(|mut parent| parent.parent.take());
    }
  }
}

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
  ///
  /// It wakes every waiting thread, every pending [`Cancelled`] and every child, none of them under a lock. It never
  /// panics, so a [`CancelGuard`] may call it while a panic unwinds.
  pub fn cancel(&self) {
    self.0.fire();
  }

  /// Whether cancellation was requested on this value or any clone.
  #[must_use]
  pub fn is_cancelled(&self) -> bool {
    self.0.is_cancelled()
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

  /// Blocks until this value or any clone is cancelled; returns at once if it already was.
  ///
  /// It blocks the calling thread: never call it on an async runtime worker; await [`Cancel::cancelled`] there.
  ///
  /// # Panics
  ///
  /// In debug builds, on an async runtime thread or a [`Lane::Leaf`](crate::io::Lane::Leaf) thread.
  ///
  /// # Examples
  ///
  /// ```
  /// let cancel = the_store::Cancel::new();
  /// let remote = cancel.clone();
  ///
  /// std::thread::scope(|scope| {
  ///   scope.spawn(move || remote.cancel());
  ///   cancel.wait();
  /// });
  ///
  /// assert!(cancel.is_cancelled());
  /// ```
  pub fn wait(&self) {
    crate::io::assert_off_runtime("Cancel::wait");
    crate::io::assert_off_leaf("Cancel::wait");
    if self.is_cancelled() {
      return;
    }

    let waiters = lock(&self.0.waiters);
    let _waiters = self
      .0
      .woken
      .wait_while(waiters, |_| !self.0.is_cancelled())
      .unwrap_or_else(PoisonError::into_inner);
  }

  /// Blocks until cancelled or until `limit` passes; `true` once cancelled. Wakes at once on a cancel.
  ///
  /// A zero `limit` is [`Cancel::is_cancelled`]. It blocks the calling thread: never call it on an async runtime
  /// worker; await [`Cancel::cancelled`] there.
  ///
  /// # Panics
  ///
  /// In debug builds, on an async runtime thread or a [`Lane::Leaf`](crate::io::Lane::Leaf) thread.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::time::Duration;
  ///
  /// let cancel = the_store::Cancel::new();
  /// assert!(!cancel.wait_timeout(Duration::from_millis(1)));
  ///
  /// cancel.cancel();
  /// assert!(cancel.wait_timeout(Duration::MAX));
  /// ```
  #[must_use]
  pub fn wait_timeout(&self, limit: Duration) -> bool {
    crate::io::assert_off_runtime("Cancel::wait_timeout");
    crate::io::assert_off_leaf("Cancel::wait_timeout");
    if limit.is_zero() || self.is_cancelled() {
      return self.is_cancelled();
    }

    let waiters = lock(&self.0.waiters);
    let _waiters = self
      .0
      .woken
      .wait_timeout_while(waiters, limit, |_| !self.0.is_cancelled())
      .unwrap_or_else(PoisonError::into_inner);

    self.is_cancelled()
  }

  /// A future that completes once this value or any clone is cancelled.
  ///
  /// It needs no executor of its own: [`wait::park_on`](crate::wait::park_on) drives it on a thread.
  ///
  /// # Examples
  ///
  /// ```
  /// let cancel = the_store::Cancel::new();
  /// cancel.cancel();
  /// the_store::wait::park_on(cancel.cancelled());
  /// ```
  pub fn cancelled(&self) -> Cancelled {
    Cancelled {
      inner: Arc::clone(&self.0),
      slot: None,
    }
  }

  /// A new `Cancel` that fires when this one does; firing it leaves this one alone.
  ///
  /// A child of a cancelled value starts cancelled. The child keeps this value's state alive; this value holds the
  /// child only weakly, and the child's registration goes when its last clone drops.
  ///
  /// # Examples
  ///
  /// ```
  /// let parent = the_store::Cancel::new();
  /// let child = parent.child();
  ///
  /// child.cancel();
  /// assert!(!parent.is_cancelled());
  ///
  /// let other = parent.child();
  /// parent.cancel();
  /// assert!(other.is_cancelled());
  /// ```
  #[must_use]
  pub fn child(&self) -> Self {
    if self.is_cancelled() {
      return Self(Arc::new(Inner::root(true)));
    }

    let mut waiters = lock(&self.0.waiters);

    if self.is_cancelled() {
      return Self(Arc::new(Inner::root(true)));
    }

    let inner = Arc::new_cyclic(|child| {
      let slot = waiters.insert(Entry::Child(child.clone()));

      Inner {
        flag: AtomicBool::new(false),
        waiters: Mutex::new(Waiters::new()),
        woken: Condvar::new(),
        parent: Some((Arc::clone(&self.0), slot)),
      }
    });
    drop(waiters);

    Self(inner)
  }

  /// A guard that cancels this value when dropped, unless defused.
  ///
  /// # Examples
  ///
  /// ```
  /// let cancel = the_store::Cancel::new();
  /// {
  ///   let _guard = cancel.guard();
  /// }
  /// assert!(cancel.is_cancelled());
  /// ```
  pub fn guard(&self) -> CancelGuard {
    CancelGuard {
      cancel: Some(self.clone()),
    }
  }
}

impl Default for Cancel {
  /// A new, independent flag that is not cancelled.
  fn default() -> Self {
    Self(Arc::new(Inner::root(false)))
  }
}

impl fmt::Debug for Cancel {
  fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter.debug_tuple("Cancel").field(&self.is_cancelled()).finish()
  }
}

/// Completes when its [`Cancel`] fires; dropping it frees its waker slot.
///
/// # Examples
///
/// ```
/// let cancel = the_store::Cancel::new();
/// let cancelled = cancel.cancelled();
/// cancel.cancel();
/// the_store::wait::park_on(cancelled);
/// ```
#[must_use = "futures do nothing unless polled"]
pub struct Cancelled {
  /// The state it waits on.
  inner: Arc<Inner>,
  /// Its waker's slot in the state's `waiters`, once a poll registered one.
  slot: Option<Slot>,
}

impl Future for Cancelled {
  type Output = ();

  fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
    let this = self.get_mut();

    if this.inner.is_cancelled() {
      return Poll::Ready(());
    }

    // A later poll with a waker that wakes the same task changes nothing.
    if let Some(slot) = this.slot {
      let mut waiters = lock(&this.inner.waiters);

      if let Some(Entry::Waker(old)) = waiters.get_mut(slot)
        && old.will_wake(context.waker())
      {
        return Poll::Pending;
      }
    }

    // The waker is cloned, and the one it replaces dropped, with no lock held: both may run a waker's own code.
    let waker = context.waker().clone();
    let mut waiters = lock(&this.inner.waiters);

    if this.inner.is_cancelled() {
      return Poll::Ready(());
    }

    let replaced = if let Some(entry) = this.slot.and_then(|slot| waiters.get_mut(slot)) {
      Some(std::mem::replace(entry, Entry::Waker(waker)))
    } else {
      this.slot = Some(waiters.insert(Entry::Waker(waker)));

      None
    };
    drop(waiters);
    drop(replaced);

    Poll::Pending
  }
}

impl Drop for Cancelled {
  fn drop(&mut self) {
    // Once the flag is set, the cancel drains the slot itself.
    if let Some(slot) = self.slot.take()
      && !self.inner.is_cancelled()
    {
      let removed = lock(&self.inner.waiters).remove(slot);
      drop(removed);
    }
  }
}

impl fmt::Debug for Cancelled {
  fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter
      .debug_struct("Cancelled")
      .field("cancelled", &self.inner.is_cancelled())
      .field("registered", &self.slot.is_some())
      .finish()
  }
}

/// Cancels its [`Cancel`] when dropped, unless [`CancelGuard::defuse`] was called.
///
/// # Examples
///
/// ```
/// let cancel = the_store::Cancel::new();
/// cancel.guard().defuse();
/// assert!(!cancel.is_cancelled());
/// ```
#[must_use = "dropping the guard at once cancels at once"]
#[derive(Debug)]
pub struct CancelGuard {
  /// The value to cancel; `None` once defused.
  cancel: Option<Cancel>,
}

impl CancelGuard {
  /// Drops the guard without cancelling.
  pub fn defuse(mut self) {
    self.cancel = None;
  }
}

impl Drop for CancelGuard {
  fn drop(&mut self) {
    if let Some(cancel) = self.cancel.take() {
      cancel.cancel();
    }
  }
}

#[cfg(test)]
mod tests;
