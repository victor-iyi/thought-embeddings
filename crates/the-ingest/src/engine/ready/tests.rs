//! Tests of `Ready`: what wakes a waiter, and where a wait is refused.

use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use the_adapter::IngestError;
use the_store::Cancel;

use super::Ready;
use crate::test_support::TestResult;

/// How long a test waits for a woken waiter before calling the wake lost.
const PATIENCE: Duration = Duration::from_secs(30);

/// Starts a thread that waits on `ready` from generation `seen` with `cancel`; its answer comes on the receiver.
fn waiter(ready: &Arc<Ready>, seen: u64, cancel: &Cancel) -> mpsc::Receiver<Result<u64, IngestError>> {
  let (sender, receiver) = mpsc::channel();
  let (ready, cancel) = (Arc::clone(ready), cancel.clone());

  std::thread::spawn(move || {
    let _ = sender.send(ready.wait(seen, &cancel));
  });

  receiver
}

#[test]
fn a_cancel_wakes_a_waiting_scheduler_at_once() -> TestResult {
  let ready = Arc::new(Ready::new());
  let cancel = Cancel::new();
  let answer = waiter(&ready, ready.generation(), &cancel);

  cancel.cancel();

  let woken = answer.recv_timeout(PATIENCE)?;

  assert!(matches!(woken, Err(IngestError::Cancelled)), "{woken:?}");
  assert!(
    !ready.is_closed() && !ready.is_abandoned(),
    "a cancel changes nothing in the set"
  );

  Ok(())
}

#[test]
fn waiting_on_a_rayon_worker_is_refused() -> TestResult {
  let ready = Ready::new();
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;

  let refused = pool.install(|| ready.wait(0, &Cancel::new()));

  assert!(
    matches!(refused, Err(IngestError::WrongThread { use_instead }) if use_instead == "the_ingest::fetch_and_build"),
    "{refused:?}"
  );

  Ok(())
}

#[test]
fn abandon_wakes_the_waiter() -> TestResult {
  let ready = Arc::new(Ready::new());
  let seen = ready.generation();
  let answer = waiter(&ready, seen, &Cancel::new());

  ready.abandon();

  let woken = answer.recv_timeout(PATIENCE)?;

  assert!(matches!(woken, Ok(generation) if generation > seen), "{woken:?}");
  assert!(ready.is_abandoned());

  Ok(())
}

#[test]
fn a_mark_a_close_and_a_poke_each_wake_the_waiter_and_only_a_close_marks_every_file() -> TestResult {
  let ready = Arc::new(Ready::new());

  for change in [
    &(|ready: &Ready| ready.mark("a.csv")) as &dyn Fn(&Ready),
    &|ready: &Ready| ready.poke(),
    &|ready: &Ready| ready.close(),
  ] {
    let seen = ready.generation();
    let answer = waiter(&ready, seen, &Cancel::new());

    change(&ready);

    assert!(matches!(answer.recv_timeout(PATIENCE)?, Ok(generation) if generation > seen));
  }

  assert!(ready.is_marked("a.csv") && ready.is_marked("b.csv") && ready.is_closed());
  assert!(!Ready::new().is_marked("b.csv"));

  Ok(())
}
