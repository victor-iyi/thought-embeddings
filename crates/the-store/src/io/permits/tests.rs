//! Permits: the count holds, every waiter wakes, the hashing class is sized and guarded, and a fork starts afresh.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Barrier, mpsc};
use std::task::Waker;
use std::time::Duration;

use super::*;
use crate::wait::park_on;

/// The threads that ask for permits at once.
const ACQUIRERS: usize = 64;

/// The permits those threads share.
const SHARED: usize = 3;

/// The async waiters woken by one release.
const ASYNC_WAITERS: usize = 8;

/// How long a test waits for a woken thread before it calls the wake lost.
const PATIENCE: Duration = Duration::from_secs(30);

/// Waits until `permits` has `count` async waiters registered.
fn until_waiting(permits: &Permits, count: usize) {
  while permits.waiting() < count {
    std::thread::yield_now();
  }
}

#[test]
fn permits_never_exceed_their_count() {
  let permits = Permits::new(SHARED);
  let inside = AtomicUsize::new(0);
  let peak = AtomicUsize::new(0);
  let first = AtomicUsize::new(0);

  // The first holders wait for each other while they hold, so the count is reached for certain.
  let together = Barrier::new(SHARED);

  std::thread::scope(|scope| {
    for _ in 0..ACQUIRERS {
      scope.spawn(|| {
        let permit = permits.acquire_blocking();
        let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
        peak.fetch_max(now, Ordering::SeqCst);

        if first.fetch_add(1, Ordering::SeqCst) < SHARED {
          together.wait();
        }

        std::thread::yield_now();
        inside.fetch_sub(1, Ordering::SeqCst);
        drop(permit);
      });
    }
  });

  assert_eq!(peak.load(Ordering::SeqCst), SHARED);
  assert_eq!(permits.in_use(), 0, "every permit was given back");
}

#[test]
fn async_acquirers_wake_when_a_blocking_holder_releases() {
  let permits = Permits::new(1);
  let held = permits.acquire_blocking();
  let done = AtomicUsize::new(0);

  std::thread::scope(|scope| {
    for _ in 0..ASYNC_WAITERS {
      scope.spawn(|| {
        drop(park_on(permits.acquire()));
        done.fetch_add(1, Ordering::SeqCst);
      });
    }

    until_waiting(&permits, ASYNC_WAITERS);
    assert_eq!(done.load(Ordering::SeqCst), 0, "nobody passes while the permit is held");

    drop(held);
  });

  assert_eq!(done.load(Ordering::SeqCst), ASYNC_WAITERS);
}

#[test]
fn a_dropped_acquire_loses_no_wake() {
  let permits = Permits::new(1);
  let held = permits.acquire_blocking();

  // The first waiter registers a waker that does nothing, and is dropped once woken: a release that woke only it
  // would leave the second waiter asleep for ever.
  let mut first = permits.acquire();
  let mut context = Context::from_waker(Waker::noop());

  assert!(Pin::new(&mut first).poll(&mut context).is_pending());

  let (sender, receiver) = mpsc::channel();

  std::thread::scope(|scope| {
    scope.spawn(|| {
      drop(park_on(permits.acquire()));
      sender.send(()).expect("the test waits for this");
    });

    until_waiting(&permits, 2);
    drop(held);
    drop(first);

    assert!(receiver.recv_timeout(PATIENCE).is_ok(), "the second waiter was woken");
  });
}

#[test]
fn hash_has_at_least_two_and_half_the_cores() {
  let cores = std::thread::available_parallelism().map_or(1, usize::from);

  assert_eq!(HASH.count(), (cores / 2).max(2));
  assert_eq!([1, 2, 3, 4, 5, 10, 64].map(hash_count_for), [2, 2, 2, 2, 2, 5, 32]);
}

#[test]
fn long_calls_is_calls_minus_two() {
  assert_eq!([1, 2, 3, 4, 8, 32].map(long_calls_for), [1, 1, 1, 2, 6, 30]);
  assert_eq!(
    LONG_CALLS.count(),
    long_calls_for(super::super::lane_threads(super::super::Lane::Call))
  );
}

#[test]
fn a_permit_count_is_fresh_in_a_forked_child() {
  /// A process id that stands for a parent.
  const PARENT: u32 = 1;
  /// A process id that stands for its forked child.
  const CHILD: u32 = 2;

  let permits = Permits::new(1);
  let inherited = permits.try_acquire_at(PARENT);

  assert!(inherited.is_some());
  assert!(permits.try_acquire_at(PARENT).is_none(), "the one permit is held");

  let fresh = permits.try_acquire_at(CHILD);

  assert!(fresh.is_some(), "the child does not wait for the parent's holder");

  drop(inherited);

  assert!(
    permits.try_acquire_at(CHILD).is_none(),
    "dropping the parent's permit freed nothing"
  );

  drop(fresh);
}

#[cfg(debug_assertions)]
#[test]
fn a_hash_holder_that_asks_for_a_permit_is_caught() {
  use std::panic::{AssertUnwindSafe, catch_unwind};

  let other = Permits::new(1);

  std::thread::scope(|scope| {
    scope.spawn(|| {
      let hashing = HASH.acquire_blocking();

      assert!(
        catch_unwind(AssertUnwindSafe(|| drop(other.acquire_blocking()))).is_err(),
        "blocking"
      );
      assert!(
        catch_unwind(AssertUnwindSafe(|| drop(other.acquire()))).is_err(),
        "async"
      );
      assert!(other.try_acquire().is_some(), "a try waits for nothing");

      drop(hashing);

      assert!(
        catch_unwind(AssertUnwindSafe(|| drop(HASH.acquire()))).is_err(),
        "HASH is never awaited"
      );
      drop(other.acquire_blocking());
    });
  });
}
