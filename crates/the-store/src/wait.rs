//! Blocking on wakes: [`park_on`] drives a future on the calling thread, a [`Watch`] ends a condition-variable wait
//! when a cancel fires, and a crate-private waiter slab holds the wakers and children a wakeable type keeps.
//!
//! ```
//! let cancel = the_store::Cancel::new();
//! let remote = cancel.clone();
//!
//! std::thread::scope(|scope| {
//!   scope.spawn(move || remote.cancel());
//!   the_store::wait::park_on(cancel.cancelled());
//! });
//!
//! assert!(cancel.is_cancelled());
//! ```

use std::future::Future;
use std::iter::Flatten;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::Instant;
use std::{mem, vec};

use crate::cancel::{Cancel, Cancelled};

/// Runs `future` to completion on this thread, parking it while the future is pending.
///
/// The future is polled again only after its waker was woken: a spurious unpark, or a park token left by an earlier
/// waker, never causes a poll.
///
/// It blocks the calling thread, so never call it on an async runtime worker; await the future there. A future whose
/// waker is never woken parks the thread forever. It drives no I/O reactor: a future that needs one (a tokio socket,
/// say) never completes here.
///
/// # Panics
///
/// In debug builds, on an async runtime thread or a [`Lane::Leaf`](crate::io::Lane::Leaf) thread.
///
/// # Examples
///
/// ```
/// assert_eq!(the_store::wait::park_on(async { 6 * 7 }), 42);
/// ```
pub fn park_on<F: Future>(future: F) -> F::Output {
  crate::io::assert_off_runtime("wait::park_on");
  crate::io::assert_off_leaf("wait::park_on");
  let mut future = pin!(future);
  let unpark = Arc::new(Unpark {
    thread: thread::current(),
    woken: AtomicBool::new(false),
  });
  let waker = Waker::from(Arc::clone(&unpark));
  let mut context = Context::from_waker(&waker);

  loop {
    if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
      return output;
    }

    while !unpark.woken.swap(false, Ordering::AcqRel) {
      thread::park();
    }
  }
}

/// The waker of [`park_on`]: it records the wake, then unparks the thread that waits for it.
struct Unpark {
  /// The thread inside [`park_on`].
  thread: Thread,
  /// Set by a wake, cleared by the thread before it polls again.
  woken: AtomicBool,
}

impl Wake for Unpark {
  fn wake(self: Arc<Self>) {
    self.wake_by_ref();
  }

  fn wake_by_ref(self: &Arc<Self>) {
    self.woken.store(true, Ordering::Release);
    self.thread.unpark();
  }
}

/// Locks `mutex`, taking its data even if a thread panicked while it held the lock.
///
/// Use it only for a mutex whose holders leave its data whole at every step (counters, queues updated in one
/// statement), so a poisoned one still holds whole data.
///
/// # Examples
///
/// ```
/// let count = std::sync::Mutex::new(1);
/// *the_store::wait::lock(&count) += 1;
///
/// assert_eq!(*the_store::wait::lock(&count), 2);
/// ```
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
  mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A mutex and the condition variable its waiters sleep on: what a [`Watch`] wakes when its cancel fires.
pub trait Condition: Send + Sync + 'static {
  /// What the mutex guards.
  type State;

  /// The mutex.
  fn state(&self) -> &Mutex<Self::State>;

  /// The condition variable that waiters of [`Condition::state`] sleep on, and that a fired cancel notifies.
  fn changed(&self) -> &Condvar;
}

/// A cancel watched while a thread waits on a [`Condition`]: once the cancel fires, every waiter of that condition
/// wakes, and [`Watch::wait_while`] returns.
///
/// Make it with no lock of the condition held (the cancel may fire at once, and its waker takes that lock), and drop
/// it after every guard a wait returned (dropping it takes the cancel's own lock).
///
/// # Examples
///
/// ```
/// use std::sync::{Arc, Condvar, Mutex};
///
/// use the_store::Cancel;
/// use the_store::wait::{Condition, Watch, lock};
///
/// #[derive(Default)]
/// struct Count {
///   value: Mutex<u64>,
///   changed: Condvar,
/// }
///
/// impl Condition for Count {
///   type State = u64;
///
///   fn state(&self) -> &Mutex<u64> {
///     &self.value
///   }
///
///   fn changed(&self) -> &Condvar {
///     &self.changed
///   }
/// }
///
/// let (count, cancel) = (Arc::new(Count::default()), Cancel::new());
/// let remote = cancel.clone();
///
/// std::thread::scope(|scope| {
///   scope.spawn(move || remote.cancel());
///
///   let watch = Watch::new(&count, &cancel);
///   let value = watch.wait_while(&count.changed, lock(&count.value), None, |value| *value == 0);
///
///   assert_eq!(*value, 0, "the cancel ended the wait, not a change");
///   assert!(watch.is_cancelled());
/// });
/// ```
pub struct Watch<'a> {
  /// The cancel watched.
  cancel: &'a Cancel,
  /// Registered with the cancel while the watch lives, holding a waker that notifies the condition.
  _cancelled: Cancelled,
}

impl<'a> Watch<'a> {
  /// Watches `cancel` for the waits on `condition`.
  pub fn new<C: Condition>(condition: &Arc<C>, cancel: &'a Cancel) -> Self {
    let mut cancelled = cancel.cancelled();
    let waker = Waker::from(Arc::new(NotifyOnCancel(Arc::clone(condition))));

    // Polled once, so the cancel holds the waker. A cancel that has already fired registers nothing; the first look
    // of a wait sees its flag.
    let _registered = Pin::new(&mut cancelled).poll(&mut Context::from_waker(&waker));

    Self {
      cancel,
      _cancelled: cancelled,
    }
  }

  /// Whether the watched cancel has fired.
  #[must_use]
  pub fn is_cancelled(&self) -> bool {
    self.cancel.is_cancelled()
  }

  /// Sleeps on `changed` with `guard` while `waiting` holds for the state, the cancel has not fired and `deadline`
  /// (when given) has not passed; returns the guard, still held.
  ///
  /// `changed` must be the condition variable of the [`Condition`] the watch was made for, and `guard` a guard of its
  /// mutex: a cancel notifies only that one.
  ///
  /// # Panics
  ///
  /// In debug builds, on an async runtime thread or a [`Lane::Leaf`](crate::io::Lane::Leaf) thread: it blocks.
  pub fn wait_while<'g, T>(
    &self,
    changed: &Condvar,
    mut guard: MutexGuard<'g, T>,
    deadline: Option<Instant>,
    mut waiting: impl FnMut(&mut T) -> bool,
  ) -> MutexGuard<'g, T> {
    crate::io::assert_off_runtime("Watch::wait_while");
    crate::io::assert_off_leaf("Watch::wait_while");

    loop {
      if !waiting(&mut guard) || self.cancel.is_cancelled() {
        return guard;
      }

      guard = match deadline {
        None => changed.wait(guard).unwrap_or_else(PoisonError::into_inner),
        Some(deadline) => {
          let left = deadline.saturating_duration_since(Instant::now());

          if left.is_zero() {
            return guard;
          }

          changed
            .wait_timeout(guard, left)
            .unwrap_or_else(PoisonError::into_inner)
            .0
        }
      };
    }
  }
}

// A cancel sets its flag before it runs its wakers, and a waiter looks at the flag under the condition's lock before
// it sleeps. Taking that lock before notifying orders this wake after the look: either the look saw the flag, or the
// waiter is already asleep and this notify ends its sleep.
/// The waker a [`Watch`] hands its cancel: takes the condition's lock, lets it go, then notifies every waiter.
struct NotifyOnCancel<C>(Arc<C>);

impl<C: Condition> Wake for NotifyOnCancel<C> {
  fn wake(self: Arc<Self>) {
    self.wake_by_ref();
  }

  fn wake_by_ref(self: &Arc<Self>) {
    drop(lock(self.0.state()));
    self.0.changed().notify_all();
  }
}

/// Where an entry sits in a [`Waiters`]: its index, and the drain it was inserted after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Slot {
  /// The entry's index in the slab.
  index: usize,
  /// The slab's drain count when the entry was inserted; a slot from before a drain names nothing.
  epoch: u64,
}

/// A slab of live registrations (wakers, children): insert and remove in O(1), and drain them all at once.
///
/// Freed indices are reused, so its length never exceeds the most registrations live at once. Removing a slot that a
/// drain already took is a no-op, even if new entries were inserted since.
#[derive(Debug)]
pub(crate) struct Waiters<T> {
  /// The entries; `None` where one was removed.
  slots: Vec<Option<T>>,
  /// Indices of `slots` that are `None`, reused before the slab grows.
  free: Vec<usize>,
  /// How many entries are `Some`.
  live: usize,
  /// How many times the slab was drained.
  epoch: u64,
}

impl<T> Waiters<T> {
  /// An empty slab.
  pub(crate) const fn new() -> Self {
    Self {
      slots: Vec::new(),
      free: Vec::new(),
      live: 0,
      epoch: 0,
    }
  }

  /// Stores `entry` and returns its slot.
  pub(crate) fn insert(&mut self, entry: T) -> Slot {
    self.live += 1;

    if let Some(index) = self.free.pop()
      && let Some(place) = self.slots.get_mut(index)
    {
      *place = Some(entry);

      return Slot {
        index,
        epoch: self.epoch,
      };
    }

    self.slots.push(Some(entry));

    Slot {
      index: self.slots.len() - 1,
      epoch: self.epoch,
    }
  }

  /// Takes the entry at `slot` out, or `None` if it was already removed or drained.
  pub(crate) fn remove(&mut self, slot: Slot) -> Option<T> {
    if slot.epoch != self.epoch {
      return None;
    }

    let entry = self.slots.get_mut(slot.index)?.take()?;
    self.free.push(slot.index);
    self.live -= 1;

    Some(entry)
  }

  /// The entry at `slot`, to replace it in place, or `None` if it was removed or drained.
  pub(crate) fn get_mut(&mut self, slot: Slot) -> Option<&mut T> {
    if slot.epoch != self.epoch {
      return None;
    }

    self.slots.get_mut(slot.index)?.as_mut()
  }

  /// Takes every entry out, leaving the slab empty; every slot handed out before is then stale.
  ///
  /// The entries are returned by value, so the caller can release its lock before it acts on them.
  pub(crate) fn drain(&mut self) -> Flatten<vec::IntoIter<Option<T>>> {
    self.epoch = self.epoch.wrapping_add(1);
    self.free.clear();
    self.live = 0;

    mem::take(&mut self.slots).into_iter().flatten()
  }

  /// How many entries are stored.
  #[cfg_attr(
    not(test),
    expect(dead_code, reason = "read by the tests; a semaphore's wait queue reads it next")
  )]
  pub(crate) const fn live(&self) -> usize {
    self.live
  }

  /// The slab's length: live entries plus freed indices waiting for reuse.
  #[cfg(test)]
  pub(crate) const fn len(&self) -> usize {
    self.slots.len()
  }
}

#[cfg(test)]
mod tests;
