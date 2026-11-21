//! `park_on` polls once per wake and never more: stray unparks and late wakes cause no poll, a wake during a poll is
//! not lost, and a cancel ends a park on its `cancelled()` future.

use std::cell::Cell;
use std::future::poll_fn;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc;

use super::*;
use crate::Cancel;

/// Times the future of `park_on_never_spins` is pending before it completes.
const PENDING_POLLS: usize = 5;

/// Unparks of the parked thread that no waker asked for, in `park_on_never_spins`.
const STRAY_UNPARKS: usize = 1_000;

#[test]
fn a_ready_future_is_polled_once() {
  let polls = Cell::new(0);

  let output = park_on(poll_fn(|_| {
    polls.set(polls.get() + 1);
    Poll::Ready(7)
  }));

  assert_eq!(output, 7);
  assert_eq!(polls.get(), 1);
}

#[test]
fn park_on_never_spins() {
  let parked = thread::current();
  let strays = AtomicUsize::new(0);
  let (wakers, handed) = mpsc::channel::<Waker>();
  let polls = Cell::new(0);

  thread::scope(|scope| {
    scope.spawn(|| {
      for _ in 0..STRAY_UNPARKS {
        parked.unpark();
        strays.fetch_add(1, Ordering::SeqCst);
        thread::yield_now();
      }
    });

    // Each waker is woken only once its share of the stray unparks has reached the parked thread.
    let strays = &strays;

    scope.spawn(move || {
      for round in 1..=PENDING_POLLS {
        let waker = handed.recv().expect("the future hands over a waker");

        while strays.load(Ordering::SeqCst) < round * STRAY_UNPARKS / PENDING_POLLS {
          thread::yield_now();
        }

        waker.wake();
      }
    });

    park_on(poll_fn(|context| {
      polls.set(polls.get() + 1);

      if polls.get() > PENDING_POLLS {
        return Poll::Ready(());
      }

      wakers.send(context.waker().clone()).expect("the waking thread listens");

      Poll::Pending
    }));
  });

  assert_eq!(polls.get(), PENDING_POLLS + 1, "one poll per wake, plus the first");
}

#[test]
fn a_wake_during_poll_is_not_lost() {
  let polls = Cell::new(0);

  park_on(poll_fn(|context| {
    polls.set(polls.get() + 1);

    if polls.get() == 1 {
      context.waker().wake_by_ref();

      return Poll::Pending;
    }

    Poll::Ready(())
  }));

  assert_eq!(polls.get(), 2);
}

#[test]
fn a_late_wake_after_completion_is_harmless() {
  let mut kept = None;

  park_on(poll_fn(|context| {
    kept = Some(context.waker().clone());
    Poll::Ready(())
  }));

  // The first call's waker, woken after it returned, leaves a park token on this thread.
  kept.expect("the first future kept its waker").wake();

  let (wakers, handed) = mpsc::channel::<Waker>();
  let polls = Cell::new(0);

  thread::scope(|scope| {
    scope.spawn(move || {
      handed.recv().expect("the future hands over a waker").wake();
    });

    park_on(poll_fn(|context| {
      polls.set(polls.get() + 1);

      if polls.get() == 1 {
        wakers.send(context.waker().clone()).expect("the waking thread listens");

        return Poll::Pending;
      }

      Poll::Ready(())
    }));
  });

  assert_eq!(polls.get(), 2, "the stray token causes no poll");
}

#[test]
fn park_on_returns_when_its_cancel_fires() {
  let cancel = Cancel::new();
  let remote = cancel.clone();

  thread::scope(|scope| {
    scope.spawn(move || remote.cancel());
    park_on(cancel.cancelled());
  });

  assert!(cancel.is_cancelled());
}

#[test]
fn the_slab_reuses_freed_slots_and_ignores_stale_ones() {
  let mut waiters = Waiters::new();
  let first = waiters.insert(1);
  let second = waiters.insert(2);

  assert_eq!(waiters.remove(first), Some(1));
  assert_eq!(waiters.remove(first), None, "a second remove is a no-op");

  let third = waiters.insert(3);
  assert_eq!(waiters.len(), 2, "the freed index is reused");
  assert_eq!(waiters.live(), 2);

  if let Some(entry) = waiters.get_mut(third) {
    *entry = 4;
  }

  let mut drained: Vec<i32> = waiters.drain().collect();
  drained.sort_unstable();
  assert_eq!(drained, [2, 4]);

  let after = waiters.insert(5);
  assert_eq!(waiters.remove(second), None, "a slot from before a drain names nothing");
  assert!(waiters.get_mut(third).is_none());
  assert_eq!(waiters.remove(after), Some(5));
  assert_eq!(waiters.live(), 0);
}
