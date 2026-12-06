//! The worker's hold sleeps until it is lifted or the feed stops, and wakes at once on either.

use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::{Duration, Instant};

use the_store::Cancel;

use crate::feed::job::Hold;

/// How soon a held worker must wake once the hold is lifted or the feed stops: far below a polling slice, and far
/// above a thread's wake-up.
const WAKE_LIMIT: Duration = Duration::from_millis(100);

/// How long the waiting thread is given to reach its wait before the hold is lifted.
const SETTLE: Duration = Duration::from_millis(50);

/// Starts a thread waiting on `hold`; the receiver gets the instant its wait ended.
fn waiting(hold: &Arc<Hold>) -> std::sync::mpsc::Receiver<Instant> {
  let (sent, ended) = channel();
  let hold = Arc::clone(hold);

  std::thread::spawn(move || {
    hold.wait();
    let _ = sent.send(Instant::now());
  });

  ended
}

#[test]
fn a_lifted_hold_wakes_the_worker_at_once() -> Result<(), Box<dyn std::error::Error>> {
  let hold = Arc::new(Hold::new(Cancel::new()));
  hold.set(true);

  let ended = waiting(&hold);
  std::thread::sleep(SETTLE);

  assert!(ended.try_recv().is_err(), "a held worker waits");

  let lifted = Instant::now();
  hold.set(false);
  let woke = ended.recv_timeout(WAKE_LIMIT * 10)?;

  println!("woke {:?} after the lift", woke - lifted);
  assert!(woke - lifted < WAKE_LIMIT, "woke {:?} after the lift", woke - lifted);

  Ok(())
}

#[test]
fn a_dropped_feed_ends_a_held_wait() -> Result<(), Box<dyn std::error::Error>> {
  let stop = Cancel::new();
  let hold = Arc::new(Hold::new(stop.clone()));
  hold.set(true);

  let ended = waiting(&hold);
  std::thread::sleep(SETTLE);

  assert!(ended.try_recv().is_err(), "a held worker waits");

  // What dropping the feed does first: its stop fires.
  let stopped = Instant::now();
  stop.cancel();
  let woke = ended.recv_timeout(WAKE_LIMIT * 10)?;

  println!("woke {:?} after the stop", woke - stopped);
  assert!(woke - stopped < WAKE_LIMIT, "woke {:?} after the stop", woke - stopped);

  // A hold set after the stop never waits: its child of a fired stop starts fired.
  hold.set(true);
  let again = waiting(&hold);
  again.recv_timeout(WAKE_LIMIT)?;

  Ok(())
}
