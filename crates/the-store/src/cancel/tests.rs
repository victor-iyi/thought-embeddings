//! A cancel is seen by every clone, wakes every waiter (threads, wakers, children) once and with no lock held, loses
//! no registration that races it, and frees what a dropped future or child registered.

use std::panic::{RefUnwindSafe, UnwindSafe, catch_unwind};
use std::sync::Barrier;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::Wake;
use std::thread;
use std::time::Instant;

use super::*;

/// Rounds of each registration race, and of the dropped-`Cancelled` loop.
const RACE_ROUNDS: usize = 10_000;

/// The larger count of threads or wakers one cancel must wake.
const MANY_WAITERS: usize = 64;

/// Children made and dropped under one parent.
const CHILDREN: usize = 1_000;

/// Depth of the chain of children that fires and drops without recursion.
const CHAIN_DEPTH: usize = 10_000;

/// `wait_timeout`'s limit when nobody cancels.
const SHORT_LIMIT: Duration = Duration::from_millis(20);

/// A waker that counts its wakes.
#[derive(Default)]
struct Count(AtomicUsize);

impl Count {
  /// How many times it was woken.
  fn woken(&self) -> usize {
    self.0.load(Ordering::SeqCst)
  }
}

impl Wake for Count {
  fn wake(self: Arc<Self>) {
    self.0.fetch_add(1, Ordering::SeqCst);
  }
}

/// A counting waker and the count it updates.
fn counting() -> (Arc<Count>, Waker) {
  let count = Arc::new(Count::default());
  let waker = Waker::from(Arc::clone(&count));

  (count, waker)
}

/// Polls `future` once with `waker`.
fn poll_with(future: &mut Cancelled, waker: &Waker) -> Poll<()> {
  Pin::new(future).poll(&mut Context::from_waker(waker))
}

/// How many registrations `cancel` holds.
fn live(cancel: &Cancel) -> usize {
  lock(&cancel.0.waiters).live()
}

/// The length of `cancel`'s waiter slab.
fn slab_len(cancel: &Cancel) -> usize {
  lock(&cancel.0.waiters).len()
}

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

#[test]
fn debug_prints_the_flag_as_before() {
  let cancel = Cancel::new();
  assert_eq!(format!("{cancel:?}"), "Cancel(false)");

  cancel.cancel();
  assert_eq!(format!("{cancel:?}"), "Cancel(true)");
}

#[test]
fn cancel_keeps_its_auto_traits() {
  fn cancel_like<T: Send + Sync + UnwindSafe + RefUnwindSafe + 'static>() {}
  fn guard_like<T: Send + Sync + 'static>() {}

  cancel_like::<Cancel>();
  guard_like::<CancelGuard>();
}

#[test]
fn cancelled_is_send_unpin_and_static() {
  fn future_like<T: Send + Unpin + 'static>() {}

  future_like::<Cancelled>();
}

#[test]
fn a_cancel_wakes_every_thread_in_wait() {
  for threads in [1, MANY_WAITERS] {
    let cancel = Cancel::new();
    let started = Barrier::new(threads + 1);

    thread::scope(|scope| {
      for _ in 0..threads {
        scope.spawn(|| {
          started.wait();
          cancel.wait();
        });
      }

      started.wait();
      cancel.cancel();
    });

    assert!(cancel.is_cancelled());
  }
}

#[test]
fn wait_timeout_is_false_after_its_limit_when_nobody_cancels() {
  let cancel = Cancel::new();
  let start = Instant::now();

  assert!(!cancel.wait_timeout(SHORT_LIMIT));
  assert!(start.elapsed() >= SHORT_LIMIT);
  assert!(!cancel.wait_timeout(Duration::ZERO));
}

#[test]
fn wait_timeout_is_true_at_once_when_already_cancelled() {
  let cancel = Cancel::new();
  cancel.cancel();

  assert!(cancel.wait_timeout(Duration::ZERO));
  assert!(cancel.wait_timeout(Duration::from_secs(3600)));
  assert!(cancel.wait_timeout(Duration::MAX));
  cancel.wait();
}

#[test]
fn a_cancel_from_another_thread_ends_wait_timeout_with_true() {
  for limit in [Duration::from_secs(3600), Duration::MAX] {
    let cancel = Cancel::new();
    let started = Barrier::new(2);

    let woken = thread::scope(|scope| {
      let waiter = scope.spawn(|| {
        started.wait();
        cancel.wait_timeout(limit)
      });

      started.wait();
      cancel.cancel();

      waiter.join().expect("the waiter returns")
    });

    assert!(woken, "a cancel ends a wait of {limit:?} with true");
  }
}

#[test]
fn a_cancel_wakes_a_registered_waker() {
  for wakers in [1, MANY_WAITERS] {
    let cancel = Cancel::new();
    let mut registered: Vec<(Arc<Count>, Cancelled)> = (0..wakers)
      .map(|_| {
        let (count, waker) = counting();
        let mut future = cancel.cancelled();
        assert!(poll_with(&mut future, &waker).is_pending());

        (count, future)
      })
      .collect();

    assert_eq!(live(&cancel), wakers);

    cancel.cancel();

    for (count, future) in &mut registered {
      assert_eq!(count.woken(), 1, "each waker is woken exactly once");
      assert!(poll_with(future, Waker::noop()).is_ready());
    }

    assert_eq!(live(&cancel), 0);
  }
}

#[test]
fn cancelled_is_ready_at_once_and_stays_ready_once_cancelled() {
  let cancel = Cancel::new();
  cancel.cancel();

  let (count, waker) = counting();
  let mut future = cancel.cancelled();

  assert!(poll_with(&mut future, &waker).is_ready());
  assert!(poll_with(&mut future, &waker).is_ready());
  assert_eq!(count.woken(), 0);
  assert_eq!(slab_len(&cancel), 0, "a ready poll registers nothing");
}

#[test]
fn a_later_poll_replaces_the_waker() {
  let cancel = Cancel::new();
  let (first, first_waker) = counting();
  let (second, second_waker) = counting();
  let mut future = cancel.cancelled();

  assert!(poll_with(&mut future, &first_waker).is_pending());
  assert!(poll_with(&mut future, &second_waker).is_pending());
  assert!(poll_with(&mut future, &second_waker).is_pending());
  assert_eq!(live(&cancel), 1);

  cancel.cancel();

  assert_eq!(second.woken(), 1);
  assert_eq!(first.woken(), 0);
}

#[test]
fn a_dropped_cancelled_frees_its_slot() {
  let cancel = Cancel::new();
  let (count, waker) = counting();

  for _ in 0..RACE_ROUNDS {
    let mut future = cancel.cancelled();
    assert!(poll_with(&mut future, &waker).is_pending());
  }

  assert_eq!(live(&cancel), 0);
  assert!(slab_len(&cancel) <= 1);

  cancel.cancel();
  assert_eq!(count.woken(), 0, "a dropped future's waker is never woken");
}

#[test]
fn a_cancel_racing_a_registration_is_never_lost() {
  let cancels: Vec<Cancel> = (0..RACE_ROUNDS).map(|_| Cancel::new()).collect();
  let round = Barrier::new(2);

  let rounds: Vec<(Poll<()>, Arc<Count>, Cancelled)> = thread::scope(|scope| {
    scope.spawn(|| {
      for cancel in &cancels {
        round.wait();
        cancel.cancel();
      }
    });

    cancels
      .iter()
      .map(|cancel| {
        let (count, waker) = counting();
        round.wait();
        let mut future = cancel.cancelled();
        let polled = poll_with(&mut future, &waker);

        (polled, count, future)
      })
      .collect()
  });

  for (index, (polled, count, _future)) in rounds.iter().enumerate() {
    assert!(
      polled.is_ready() || count.woken() == 1,
      "round {index}: the poll was pending and its waker was never woken"
    );
  }
}

#[test]
fn a_child_fires_with_its_parent() {
  let parent = Cancel::new();
  let child = parent.child();
  let grandchild = child.child();

  parent.cancel();

  assert!(child.is_cancelled());
  assert!(grandchild.is_cancelled());
}

#[test]
fn a_cancelled_child_leaves_its_parent_alone() {
  let parent = Cancel::new();
  let child = parent.child();
  let sibling = parent.child();

  child.cancel();

  assert!(!parent.is_cancelled());
  assert!(!sibling.is_cancelled());
  assert_eq!(live(&parent), 2, "a cancelled child stays registered until it drops");

  drop(child);
  assert_eq!(live(&parent), 1);
}

#[test]
fn a_child_of_a_cancelled_parent_starts_cancelled() {
  let parent = Cancel::new();
  parent.cancel();

  let child = parent.child();

  assert!(child.is_cancelled());
  assert_eq!(slab_len(&parent), 0, "it registers nothing");
}

#[test]
fn a_dropped_child_unregisters_from_its_parent() {
  let parent = Cancel::new();

  for _ in 0..CHILDREN {
    let child = parent.child();
    let clone = child.clone();
    drop(child);
    assert_eq!(live(&parent), 1, "a child stays registered while a clone lives");
    drop(clone);
  }

  let children: Vec<Cancel> = (0..CHILDREN).map(|_| parent.child()).collect();
  assert_eq!(live(&parent), CHILDREN);

  drop(children);
  assert_eq!(live(&parent), 0);
  assert!(slab_len(&parent) <= CHILDREN);
}

/// A chain of `CHAIN_DEPTH` values, each a child of the one before.
fn chain() -> Vec<Cancel> {
  let mut chain = vec![Cancel::new()];

  for _ in 1..CHAIN_DEPTH {
    let next = chain.last().map(Cancel::child).expect("the chain has a root");
    chain.push(next);
  }

  chain
}

#[test]
fn a_chain_of_children_fires_and_drops_without_recursion() {
  let mut leaf_first = chain();
  leaf_first[0].cancel();
  assert!(leaf_first.iter().all(Cancel::is_cancelled));

  while let Some(cancel) = leaf_first.pop() {
    drop(cancel);
  }

  let root_first = chain();
  root_first[0].cancel();
  assert!(root_first.iter().all(Cancel::is_cancelled));

  for cancel in root_first {
    drop(cancel);
  }

  // Unfired, so every link is still registered when the leaf's drop unlinks the whole chain.
  let unfired = chain();
  let root = unfired[0].clone();

  for cancel in unfired {
    drop(cancel);
  }

  assert_eq!(live(&root), 0);
  assert!(!root.is_cancelled());
}

#[test]
fn a_guard_fires_on_drop() {
  let cancel = Cancel::new();
  let guard = cancel.guard();

  assert!(!cancel.is_cancelled());

  drop(guard);
  assert!(cancel.is_cancelled());
}

#[test]
fn a_defused_guard_does_not_fire() {
  let cancel = Cancel::new();
  cancel.guard().defuse();

  assert!(!cancel.is_cancelled());
}

#[test]
fn a_guard_fires_while_a_panic_unwinds() {
  let cancel = Cancel::new();
  let child = cancel.child();

  let unwound = catch_unwind(|| {
    let _guard = child.guard();
    panic!("the scope fails");
  });

  assert!(unwound.is_err());
  assert!(child.is_cancelled());
  assert!(!cancel.is_cancelled());
}

#[test]
fn a_cancel_during_child_creation_is_never_lost() {
  let cancels: Vec<Cancel> = (0..RACE_ROUNDS).map(|_| Cancel::new()).collect();
  let round = Barrier::new(2);

  let children: Vec<Cancel> = thread::scope(|scope| {
    scope.spawn(|| {
      for cancel in &cancels {
        round.wait();
        cancel.cancel();
      }
    });

    cancels
      .iter()
      .map(|cancel| {
        round.wait();
        cancel.child()
      })
      .collect()
  });

  for (index, child) in children.iter().enumerate() {
    assert!(
      child.is_cancelled(),
      "round {index}: the child missed its parent's cancel"
    );
  }
}

/// A waker that re-enters the `Cancel` that woke it, and asserts no lock is held while it runs.
struct ReEnter {
  /// The value it waits on.
  cancel: Cancel,
  /// The parent whose cancel fires `cancel`, if any.
  parent: Option<Cancel>,
  /// How many times it was woken.
  woken: AtomicUsize,
}

impl Wake for ReEnter {
  fn wake(self: Arc<Self>) {
    assert!(
      self.cancel.0.waiters.try_lock().is_ok(),
      "a waker runs under its cancel's lock"
    );

    if let Some(parent) = &self.parent {
      assert!(
        parent.0.waiters.try_lock().is_ok(),
        "a child's waker runs under its parent's lock"
      );
    }

    let mut again = self.cancel.cancelled();
    assert!(poll_with(&mut again, Waker::noop()).is_ready());
    assert!(self.cancel.child().is_cancelled());
    self.cancel.cancel();

    self.woken.fetch_add(1, Ordering::SeqCst);
  }
}

#[test]
fn a_waker_that_re_enters_its_cancel_does_not_deadlock() {
  let parent = Cancel::new();
  let child = parent.child();

  let on_parent = Arc::new(ReEnter {
    cancel: parent.clone(),
    parent: None,
    woken: AtomicUsize::new(0),
  });
  let on_child = Arc::new(ReEnter {
    cancel: child.clone(),
    parent: Some(parent.clone()),
    woken: AtomicUsize::new(0),
  });

  let mut parent_future = parent.cancelled();
  let mut child_future = child.cancelled();
  assert!(poll_with(&mut parent_future, &Waker::from(Arc::clone(&on_parent))).is_pending());
  assert!(poll_with(&mut child_future, &Waker::from(Arc::clone(&on_child))).is_pending());

  parent.cancel();

  assert_eq!(on_parent.woken.load(Ordering::SeqCst), 1);
  assert_eq!(on_child.woken.load(Ordering::SeqCst), 1);
}
