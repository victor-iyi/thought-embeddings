//! `Flight`: callers share one run, a waiter that leaves leaves the work to the others, the last to leave stops it,
//! nothing is kept, a panic reaches everyone; and blocking holders and async waiters sharing one count of permits.

use std::sync::atomic::{AtomicUsize, Ordering};

use futures_util::future::join_all;
use the_store::io::{Lane, Permits};

use super::*;
use crate::testing::{PATIENCE, SHORT, on_user_runtime};
use crate::{block_on, blocking};

/// The callers that ask for one key at once.
const CALLERS: usize = 64;

/// The blocking holders and the async waiters of the shared-count test, each.
const SHARERS: usize = 8;

/// The test's work: waits for `release`, then gives `value`.
fn released(release: Cancel, value: u32) -> impl FnOnce(Cancel) -> std::pin::Pin<Box<dyn Future<Output = u32> + Send>> {
  move |_| {
    Box::pin(async move {
      release.cancelled().await;

      value
    })
  }
}

/// The test's work that heeds its cancel: keeps the cancel it is given in `stash`, then gives `value` once `release`
/// fires, or 0 if its own cancel fires first.
fn heeding(
  release: Cancel,
  value: u32,
  stash: Arc<Mutex<Option<Cancel>>>,
) -> impl FnOnce(Cancel) -> std::pin::Pin<Box<dyn Future<Output = u32> + Send>> {
  move |own: Cancel| {
    *stash.lock().expect("no test panicked") = Some(own.clone());

    Box::pin(async move {
      tokio::select! {
        biased;
        () = own.cancelled() => 0,
        () = release.cancelled() => value,
      }
    })
  }
}

#[test]
fn a_cancelled_leader_leaves_the_work_running_for_a_follower() {
  let flight = Flight::<&str, u32>::new();
  let release = Cancel::new();
  let leader = Cancel::new();
  let follower = Cancel::new();
  let stash = Arc::new(Mutex::new(None::<Cancel>));

  let (first, second, own) = on_user_runtime(async {
    let lead = flight.run("key", &leader, heeding(release.clone(), 1, Arc::clone(&stash)));
    let follow = flight.run("key", &follower, released(release.clone(), 2));
    let steps = async {
      tokio::time::sleep(SHORT).await;
      leader.cancel();
      tokio::time::sleep(SHORT).await;

      let own = stash.lock().expect("no test panicked").clone();

      assert_eq!(flight.in_flight(), 1, "the work goes on for the follower");
      release.cancel();

      own
    };

    tokio::join!(lead, follow, steps)
  });

  let own = own.expect("the leader started the work");

  assert!(matches!(first, Err(IoError::Cancelled)), "{first:?}");
  assert!(!own.is_cancelled(), "the work's cancel is its own, not the leader's");
  assert_eq!(second.ok(), Some(1), "the follower got the leader's run, not its own");
}

#[test]
fn the_work_is_cancelled_only_when_every_waiter_is_gone() {
  let flight = Flight::<u8, u8>::new();
  let own = Arc::new(Mutex::new(None::<Cancel>));
  let stash = Arc::clone(&own);
  let work = move |cancel: Cancel| {
    *stash.lock().expect("no test panicked") = Some(cancel.clone());

    async move {
      cancel.cancelled().await;

      0
    }
  };
  let never = |_: Cancel| async { 1 };

  let outside = Cancel::new();
  let mut first = Box::pin(flight.run(1, &outside, work));
  let mut second = Box::pin(flight.run(1, &outside, never));

  assert!(first.as_mut().now_or_never().is_none());
  assert!(second.as_mut().now_or_never().is_none());

  let own = own
    .lock()
    .expect("no test panicked")
    .clone()
    .expect("the first caller started the work");

  drop(first);

  assert!(!own.is_cancelled(), "one waiter is left");

  drop(second);

  assert!(own.is_cancelled(), "the last waiter left");

  let gone = std::time::Instant::now() + PATIENCE;

  while flight.in_flight() > 0 && std::time::Instant::now() < gone {
    std::thread::yield_now();
  }

  assert_eq!(flight.in_flight(), 0, "the entry goes once the cancelled work ends");
}

#[test]
fn a_caller_after_the_last_waiter_left_waits_for_the_cancelled_run_to_end() {
  let flight = Flight::<u8, u32>::new();
  let release = Cancel::new();
  let builds = Arc::new(AtomicUsize::new(0));

  let value = on_user_runtime(async {
    // A run that cannot heed its cancel: it ends only on `release`.
    let gone = Cancel::new();
    let mut abandoned = Box::pin(flight.run(7, &gone, released(release.clone(), 1)));

    assert!(abandoned.as_mut().now_or_never().is_none());
    drop(abandoned);

    let later = Cancel::new();
    let fresh = {
      let builds = Arc::clone(&builds);

      flight.run(7, &later, move |_| async move {
        builds.fetch_add(1, Ordering::SeqCst);

        2
      })
    };
    let steps = async {
      tokio::time::sleep(SHORT).await;

      assert_eq!(
        builds.load(Ordering::SeqCst),
        0,
        "no second run while the cancelled one winds down"
      );
      assert_eq!(flight.in_flight(), 1);
      release.cancel();
    };

    let (value, ()) = tokio::join!(fresh, steps);

    value
  });

  assert_eq!(value.ok(), Some(2), "the later caller ran its own work");
  assert_eq!(builds.load(Ordering::SeqCst), 1);
  assert_eq!(flight.in_flight(), 0);
}

#[test]
fn sixty_four_callers_build_once() {
  let flight = Flight::<u8, usize>::new();
  let builds = Arc::new(AtomicUsize::new(0));
  let release = Cancel::new();

  let caller = &release;

  let values = on_user_runtime(async {
    let callers = (0..CALLERS).map(|_| {
      let builds = Arc::clone(&builds);

      flight.run(0, caller, move |_| async move {
        builds.fetch_add(1, Ordering::SeqCst);
        tokio::time::sleep(SHORT).await;

        42
      })
    });

    join_all(callers).await
  });

  assert!(values.iter().all(|value| matches!(value, Ok(42))), "{values:?}");
  assert_eq!(builds.load(Ordering::SeqCst), 1);
}

#[test]
fn the_entry_is_removed_when_the_work_ends() {
  let flight = Flight::<u8, u8>::new();
  let release = Cancel::new();
  let caller = Cancel::new();

  let value = on_user_runtime(async {
    let run = flight.run(3, &caller, {
      let release = release.clone();

      move |_| async move {
        release.cancelled().await;

        9
      }
    });
    let check = async {
      tokio::time::sleep(SHORT).await;

      assert_eq!(flight.in_flight(), 1, "in flight while it runs");
      release.cancel();
    };

    let (value, ()) = tokio::join!(run, check);

    value
  });

  assert_eq!(value.ok(), Some(9));
  assert_eq!(flight.in_flight(), 0, "gone before the waiter woke");
}

#[test]
fn a_panic_in_flight_reaches_every_waiter() {
  let flight = Flight::<u8, u8>::new();
  let release = Cancel::new();
  let callers = [Cancel::new(), Cancel::new()];

  let (first, second) = on_user_runtime(async {
    let panicking = {
      let release = release.clone();

      move |_| async move {
        release.cancelled().await;
        panic!("the work gave up");
      }
    };
    let first = flight.run(5, &callers[0], panicking);
    let second = flight.run(5, &callers[1], |_| async { 0 });
    let fire = async {
      tokio::time::sleep(SHORT).await;
      release.cancel();
    };

    let (first, second, ()) = tokio::join!(first, second, fire);

    (first, second)
  });

  for result in [first, second] {
    assert!(
      matches!(&result, Err(IoError::Panicked { what }) if what == "the work gave up"),
      "{result:?}"
    );
  }

  assert_eq!(flight.in_flight(), 0);
}

#[test]
fn blocking_holders_and_async_waiters_share_one_count() {
  /// One permit, for this test alone.
  static ONE: Permits = Permits::new(1);

  let inside = Arc::new(AtomicUsize::new(0));
  let peak = Arc::new(AtomicUsize::new(0));
  let done = Arc::new(AtomicUsize::new(0));

  let enter = |inside: &AtomicUsize, peak: &AtomicUsize| {
    let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
    peak.fetch_max(now, Ordering::SeqCst);
  };

  std::thread::scope(|scope| {
    for _ in 0..SHARERS {
      let (inside, peak, done) = (Arc::clone(&inside), Arc::clone(&peak), Arc::clone(&done));

      scope.spawn(move || {
        let cancel = Cancel::new();
        let held = blocking(Lane::Call, &cancel, move |_| {
          let permit = ONE.acquire_blocking();
          enter(&inside, &peak);
          std::thread::yield_now();
          inside.fetch_sub(1, Ordering::SeqCst);
          drop(permit);
        });

        if block_on(held, &cancel).is_ok_and(|held| held.is_ok()) {
          done.fetch_add(1, Ordering::SeqCst);
        }
      });
    }

    for _ in 0..SHARERS {
      let (inside, peak, done) = (Arc::clone(&inside), Arc::clone(&peak), Arc::clone(&done));

      scope.spawn(move || {
        let waited = async move {
          let permit = ONE.acquire().await;
          enter(&inside, &peak);
          tokio::task::yield_now().await;
          inside.fetch_sub(1, Ordering::SeqCst);
          drop(permit);
        };

        // The timer is made on the runtime, which drives it.
        let bounded = async move { tokio::time::timeout(PATIENCE, waited).await };

        if block_on(bounded, &Cancel::new()).is_ok_and(|waited| waited.is_ok()) {
          done.fetch_add(1, Ordering::SeqCst);
        }
      });
    }
  });

  assert_eq!(
    done.load(Ordering::SeqCst),
    2 * SHARERS,
    "every holder and waiter finished"
  );
  assert_eq!(peak.load(Ordering::SeqCst), 1);
}
