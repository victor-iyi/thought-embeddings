//! The registry holds only live wakes; a wake is never missed between a look and a wait, and a cancel ends a wait.

use std::sync::Arc;
use std::sync::mpsc::sync_channel;
use std::time::{Duration, Instant};

use the_store::{Cancel, Key};

use super::{Registry, Signal, Wake};

/// The distinct runs whose wakes are taken and dropped.
const RUNS: u64 = 100;

/// The rounds of a signal given between a look and a wait.
const ROUNDS: usize = 1_000;

/// A wait no test should see the end of.
const LONG: Duration = Duration::from_secs(10);

/// What a wait that wakes must come back within.
const SOON: Duration = Duration::from_secs(2);

/// The key of run `index`.
fn run(index: u64) -> Key {
  Key::from(blake3::hash(&index.to_le_bytes()))
}

#[test]
fn the_wake_registry_drops_dead_entries() {
  let registry = Registry::new();

  for index in 0..RUNS {
    let wake = registry.wake(&run(index));

    assert_eq!(registry.entries(), 1, "the dead entry before it went at this insert");
    assert_eq!(registry.live(), 1);

    drop(wake);
  }

  assert_eq!(registry.live(), 0, "no live wake at the end");

  registry.notify(&run(RUNS + 1), Signal::Journal);

  assert!(registry.entries() <= 1, "a notify with no live wake adds no entry");
}

#[test]
fn a_wake_is_never_missed_between_poll_and_wait() {
  let wake = Arc::new(Wake::default());
  let cancel = Cancel::new();
  let (go, ready) = sync_channel::<()>(0);

  let writer = std::thread::spawn({
    let wake = Arc::clone(&wake);

    move || {
      // Each round: told to go once the waiter has looked, it signals before or during the waiter's wait.
      while ready.recv().is_ok() {
        wake.bump(Signal::Journal);
      }
    }
  });

  for round in 0..ROUNDS {
    let seen = wake.seen(Signal::Journal);
    go.send(())
      .unwrap_or_else(|_| panic!("the writer left in round {round}"));

    let started = Instant::now();
    let now = wake.wait(Signal::Journal, seen, LONG, &cancel);

    assert_ne!(now, seen, "round {round} saw the signal");
    assert!(started.elapsed() < SOON, "round {round} woke at once");
  }

  drop(go);
  writer.join().unwrap_or_else(|_| panic!("the writer panicked"));
}

#[test]
fn a_cancel_ends_a_wait_at_once_even_when_it_came_first() {
  let wake = Arc::new(Wake::default());

  let cancelled = Cancel::new();
  cancelled.cancel();
  let started = Instant::now();
  wake.wait(Signal::Control, 0, LONG, &cancelled);

  assert!(started.elapsed() < SOON, "a cancel set before the wait");

  let cancel = Cancel::new();
  let sleeper = std::thread::spawn({
    let (wake, cancel) = (Arc::clone(&wake), cancel.clone());

    move || {
      let started = Instant::now();
      wake.wait(Signal::Control, 0, LONG, &cancel);

      started.elapsed()
    }
  });

  std::thread::sleep(Duration::from_millis(50));
  cancel.cancel();

  let waited = sleeper.join().unwrap_or_else(|_| panic!("the waiter panicked"));

  assert!(waited < SOON, "a cancel during the wait: {waited:?}");
}
