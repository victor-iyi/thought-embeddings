//! [`Permits`]: a count of holders that blocking threads and async tasks share, and [`HASH`], the hashing class.

use std::cell::Cell;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::task::{Context, Poll, Waker};
use std::thread::{self, ThreadId};

use crate::wait::{Slot, Waiters, lock};

// Half the cores keeps hashing from crowding out the work that feeds it; two keeps a small machine from serialising
// every hash.
/// The hashing class: buffers hashed at once, `max(2, cores / 2)`; taken only with [`Permits::acquire_blocking`].
///
/// A holder waits for nothing while it holds one: it hashes one buffer and drops the permit on the same thread.
///
/// # Examples
///
/// ```
/// let permit = the_store::io::HASH.acquire_blocking();
/// // ... hash one buffer ...
/// drop(permit);
/// ```
pub static HASH: Permits = Permits::sized_by(hash_count);

/// The hashing permits of this machine.
fn hash_count() -> usize {
  hash_count_for(std::thread::available_parallelism().map_or(1, usize::from))
}

/// The hashing permits of a machine of `cores` cores.
pub(super) const fn hash_count_for(cores: usize) -> usize {
  let half = cores / 2;

  if half > 2 { half } else { 2 }
}

// Two call threads are always left for short calls (a local read, a single fetch): a batch that took every one would
// make them wait for the whole batch.
/// The long-call class: call-lane threads that may hold one key's work of a batch (a prefetch or a push of many
/// keys) at once, `max(1, THE_IO_CALLS - 2)`; a batch takes one with [`Permits::acquire_blocking`] per key.
///
/// # Examples
///
/// ```
/// use the_store::io::LONG_CALLS;
///
/// assert!(LONG_CALLS.count() >= 1);
/// ```
pub static LONG_CALLS: Permits = Permits::sized_by(long_calls_count);

/// The long-call permits of this process: from the call lane's threads.
fn long_calls_count() -> usize {
  long_calls_for(super::lane_threads(super::Lane::Call))
}

/// The long-call permits of a call lane of `calls` threads.
pub(super) const fn long_calls_for(calls: usize) -> usize {
  let left = calls.saturating_sub(2);

  if left > 1 { left } else { 1 }
}

thread_local! {
  /// How many [`HASH`] permits this thread holds.
  static HASH_HELD: Cell<usize> = const { Cell::new(0) };
}

/// How a [`Permits`] learns its count.
#[derive(Clone, Copy)]
enum Size {
  /// A count fixed when it was made.
  Fixed(usize),
  /// A count read once, at first use.
  By(fn() -> usize),
}

/// What a [`Permits`] guards.
struct State {
  /// The process this state belongs to; 0 before first use.
  pid: u32,
  /// Permits held now.
  in_use: usize,
  /// The wakers of async acquirers waiting for a permit.
  waiters: Waiters<Waker>,
}

// Every release wakes every waiter, and each re-checks: a waiter dropped after its wake cannot swallow the one wake
// another needed. There is no fairness promise. The pid makes it safe across `fork`: a child inherits permits held by
// parent threads that do not exist there, so the first use under a new pid starts from zero and forgets (never wakes,
// never drops) the parent's wakers.
/// A count of holders shared by blocking threads ([`Permits::acquire_blocking`]) and async tasks
/// ([`Permits::acquire`]).
///
/// A [`Permit`] is released when dropped. Every release wakes every waiter; there is no fairness promise.
///
/// # Examples
///
/// ```
/// use the_store::io::Permits;
///
/// static TWO: Permits = Permits::new(2);
///
/// let first = TWO.acquire_blocking();
/// let second = the_store::wait::park_on(TWO.acquire());
///
/// assert!(TWO.try_acquire().is_none(), "both are held");
/// drop((first, second));
/// assert!(TWO.try_acquire().is_some());
/// ```
pub struct Permits {
  /// How the count is set.
  size: Size,
  /// The count, once resolved.
  count: OnceLock<usize>,
  /// Holders and async waiters.
  state: Mutex<State>,
  /// Signalled on every release, for blocking waiters.
  freed: Condvar,
}

impl fmt::Debug for Permits {
  fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    let in_use = lock(&self.state).in_use;

    formatter
      .debug_struct("Permits")
      .field("count", &self.count())
      .field("in_use", &in_use)
      .finish_non_exhaustive()
  }
}

impl Permits {
  /// `count` permits; a count of 0 is raised to 1, so a holder can always make progress.
  ///
  /// # Examples
  ///
  /// ```
  /// assert_eq!(the_store::io::Permits::new(3).count(), 3);
  /// ```
  #[must_use]
  pub const fn new(count: usize) -> Self {
    Self::with(Size::Fixed(count))
  }

  /// As many permits as `count` returns, called once, at first use; a count of 0 is raised to 1.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::io::Permits;
  ///
  /// static LATE: Permits = Permits::sized_by(|| 4);
  /// assert_eq!(LATE.count(), 4);
  /// ```
  #[must_use]
  pub const fn sized_by(count: fn() -> usize) -> Self {
    Self::with(Size::By(count))
  }

  /// Permits sized by `size`, none held.
  const fn with(size: Size) -> Self {
    Self {
      size,
      count: OnceLock::new(),
      state: Mutex::new(State {
        pid: 0,
        in_use: 0,
        waiters: Waiters::new(),
      }),
      freed: Condvar::new(),
    }
  }

  /// How many permits there are.
  #[must_use]
  pub fn count(&self) -> usize {
    *self.count.get_or_init(|| {
      let count = match self.size {
        Size::Fixed(count) => count,
        Size::By(count) => count(),
      };

      count.max(1)
    })
  }

  /// A permit if one is free now, else `None`.
  ///
  /// # Examples
  ///
  /// ```
  /// let one = the_store::io::Permits::new(1);
  /// let held = one.try_acquire();
  ///
  /// assert!(held.is_some());
  /// assert!(one.try_acquire().is_none());
  /// ```
  #[must_use]
  pub fn try_acquire(&self) -> Option<Permit<'_>> {
    self.try_acquire_at(std::process::id())
  }

  /// [`Permits::try_acquire`] as if this process were `pid`.
  pub(crate) fn try_acquire_at(&self, pid: u32) -> Option<Permit<'_>> {
    let count = self.count();
    let mut state = self.state_at(pid);

    if state.in_use >= count {
      return None;
    }

    state.in_use += 1;
    drop(state);

    Some(self.granted(pid))
  }

  /// A permit, blocking this thread until one is free.
  ///
  /// It blocks, so never call it on an async runtime thread (debug builds panic there); await
  /// [`Permits::acquire`] instead. A thread holding a [`HASH`] permit must not ask for another permit.
  ///
  /// # Panics
  ///
  /// In debug builds: on an async runtime thread; on a [`Lane::Leaf`](super::Lane::Leaf) thread for any permits
  /// other than [`HASH`]; and on a thread that already holds a [`HASH`] permit.
  ///
  /// # Examples
  ///
  /// ```
  /// let permits = the_store::io::Permits::new(1);
  /// let permit = permits.acquire_blocking();
  ///
  /// assert!(permits.try_acquire().is_none());
  /// drop(permit);
  /// ```
  pub fn acquire_blocking(&self) -> Permit<'_> {
    super::assert_off_runtime("Permits::acquire_blocking");
    debug_assert!(
      super::lane() != Some(super::Lane::Leaf) || std::ptr::eq(self, &raw const HASH),
      "a leaf-lane thread waits on nothing but a HASH permit: run a job that takes another permit on the call lane"
    );
    assert_no_hash_held();

    let pid = std::process::id();
    let count = self.count();
    let mut state = self.state_at(pid);

    while state.in_use >= count {
      state = self.freed.wait(state).unwrap_or_else(PoisonError::into_inner);
    }

    state.in_use += 1;
    drop(state);

    self.granted(pid)
  }

  /// A future that resolves to a permit once one is free.
  ///
  /// Dropping it before it resolves gives up its place and loses no other waiter's wake. [`HASH`] is never taken
  /// this way.
  ///
  /// # Examples
  ///
  /// ```
  /// let permits = the_store::io::Permits::new(1);
  /// let permit = the_store::wait::park_on(permits.acquire());
  /// drop(permit);
  /// ```
  pub fn acquire(&self) -> Acquire<'_> {
    debug_assert!(
      !std::ptr::eq(self, &raw const HASH),
      "HASH is taken only with `acquire_blocking`"
    );
    assert_no_hash_held();

    Acquire {
      permits: self,
      slot: None,
    }
  }

  /// The state, reset first if it was last used by another process (this one is a forked child).
  fn state_at(&self, pid: u32) -> MutexGuard<'_, State> {
    let mut state = lock(&self.state);

    if state.pid != pid {
      if state.pid != 0 {
        state.in_use = 0;
        // The parent's wakers belong to tasks that do not exist here: forgotten, never woken or dropped.
        std::mem::forget(state.waiters.drain());
      }

      state.pid = pid;
    }

    state
  }

  /// A permit just counted under `pid`, noting a [`HASH`] holder.
  fn granted(&self, pid: u32) -> Permit<'_> {
    let holder = std::ptr::eq(self, &raw const HASH).then(|| {
      HASH_HELD.set(HASH_HELD.get() + 1);

      thread::current().id()
    });

    Permit {
      permits: self,
      pid,
      holder,
    }
  }

  /// Gives back a permit taken under `pid`; nothing when that is not this process, or the state has moved on.
  fn release(&self, pid: u32) {
    if pid != std::process::id() {
      return;
    }

    let mut state = lock(&self.state);

    if state.pid != pid {
      return;
    }

    state.in_use = state.in_use.saturating_sub(1);

    let wakers = state.waiters.drain();
    drop(state);

    self.freed.notify_all();
    wakers.for_each(Waker::wake);
  }

  /// How many async acquirers wait now.
  #[cfg(test)]
  pub(crate) fn waiting(&self) -> usize {
    lock(&self.state).waiters.live()
  }

  /// How many permits are held now.
  #[cfg(test)]
  pub(crate) fn in_use(&self) -> usize {
    lock(&self.state).in_use
  }
}

/// Panics in debug builds when this thread holds a [`HASH`] permit: a hash holder waits for nothing.
fn assert_no_hash_held() {
  debug_assert!(
    HASH_HELD.get() == 0,
    "a thread holding a HASH permit asked for another permit: hash one buffer, drop the permit, then ask"
  );
}

/// One held permit of a [`Permits`]; dropping it gives it back.
///
/// A [`HASH`] permit is dropped on the thread that took it.
#[must_use = "a permit is given back as soon as it is dropped"]
pub struct Permit<'a> {
  /// Where it came from.
  permits: &'a Permits,
  /// The process it was taken in: dropped in another (a forked child), it gives nothing back.
  pid: u32,
  /// The thread that took it, for a [`HASH`] permit.
  holder: Option<ThreadId>,
}

impl fmt::Debug for Permit<'_> {
  fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter
      .debug_struct("Permit")
      .field("pid", &self.pid)
      .finish_non_exhaustive()
  }
}

impl Drop for Permit<'_> {
  fn drop(&mut self) {
    if let Some(holder) = self.holder {
      debug_assert_eq!(
        holder,
        thread::current().id(),
        "a HASH permit is dropped where it was taken"
      );
      HASH_HELD.set(HASH_HELD.get().saturating_sub(1));
    }

    self.permits.release(self.pid);
  }
}

/// The future of [`Permits::acquire`]: resolves to a [`Permit`]; dropped, it frees its place among the waiters.
#[must_use = "futures do nothing unless polled"]
pub struct Acquire<'a> {
  /// Where the permit comes from.
  permits: &'a Permits,
  /// Where this future's waker is registered, once it waited.
  slot: Option<Slot>,
}

impl fmt::Debug for Acquire<'_> {
  fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    formatter
      .debug_struct("Acquire")
      .field("waiting", &self.slot.is_some())
      .finish_non_exhaustive()
  }
}

impl<'a> Future for Acquire<'a> {
  type Output = Permit<'a>;

  fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
    let permits = self.permits;
    let pid = std::process::id();
    let count = permits.count();
    let mut state = permits.state_at(pid);

    if state.in_use < count {
      state.in_use += 1;

      if let Some(slot) = self.slot.take() {
        state.waiters.remove(slot);
      }

      drop(state);

      return Poll::Ready(permits.granted(pid));
    }

    // A release drains every waker, so a slot from before it names nothing and a new one is taken.
    let replaced = match self.slot.and_then(|slot| state.waiters.get_mut(slot)) {
      Some(waker) if waker.will_wake(context.waker()) => None,
      Some(waker) => Some(std::mem::replace(waker, context.waker().clone())),
      None => {
        self.slot = Some(state.waiters.insert(context.waker().clone()));

        None
      }
    };

    drop(state);
    drop(replaced);

    Poll::Pending
  }
}

impl Drop for Acquire<'_> {
  fn drop(&mut self) {
    if let Some(slot) = self.slot.take() {
      let removed = lock(&self.permits.state).waiters.remove(slot);
      drop(removed);
    }
  }
}

#[cfg(test)]
mod tests;
