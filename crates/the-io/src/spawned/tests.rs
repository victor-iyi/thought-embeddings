//! `spawned`: a cancel wins, a panic comes back mapped, and a dropped call aborts its task or lets it run on.
//!
//! # Examples
//!
//! `cargo test -p the-io spawned` runs them all; `a_dropped_call_aborts_its_task` is the one a reader starts with.

use std::future::Future;

use tokio::sync::oneshot;
use tokio::time::timeout;

use super::*;
use crate::testing::{PATIENCE, on_user_runtime};

/// The panic text every test call names.
///
/// # Examples
///
/// Shown in use by `a_panic_comes_back_as_the_callers_mapping_of_panicked`.
const WHAT: &str = "a test task panicked";

/// The error of a test call: the bridge's own, unchanged.
///
/// # Examples
///
/// Shown in use by `a_value_and_an_error_of_the_work_come_back_unchanged`.
type Outcome<T> = Result<T, IoError>;

/// `spawned` with the bridge's errors passed through as they are.
///
/// # Examples
///
/// Shown in use by `a_cancel_that_already_fired_never_starts_the_work`.
fn call<T, Fut>(cancel: &Cancel, on_drop: OnDrop, work: impl FnOnce(Cancel) -> Fut) -> impl Future<Output = Outcome<T>>
where
  Fut: Future<Output = Outcome<T>> + Send + 'static,
  T: Send + 'static,
{
  spawned(cancel, on_drop, WHAT, |error| error, work)
}

#[test]
fn a_cancel_that_already_fired_never_starts_the_work() {
  let cancel = Cancel::new();
  cancel.cancel();

  let (sender, receiver) = oneshot::channel::<()>();
  let outcome = on_user_runtime(call(&cancel, OnDrop::Abort, move |_| async move {
    let _ = sender.send(());

    Ok(())
  }));

  assert!(matches!(outcome, Err(IoError::Cancelled)), "{outcome:?}");
  assert!(
    on_user_runtime(receiver).is_err(),
    "the work was never spawned, so its sender was dropped unsent"
  );
}

#[test]
fn a_cancel_wins_over_a_value_ready_at_the_same_time() {
  let cancel = Cancel::new();
  let (started, ready) = oneshot::channel::<()>();

  let outcome = on_user_runtime(async {
    let waiting = call(&cancel, OnDrop::RunOn, move |child| async move {
      let _ = started.send(());
      child.cancelled().await;

      Ok(42)
    });

    let firing = async {
      let _ = ready.await;
      cancel.cancel();
    };

    timeout(PATIENCE, async { tokio::join!(waiting, firing).0 }).await
  });

  assert!(matches!(outcome, Ok(Err(IoError::Cancelled))), "{outcome:?}");
}

#[test]
fn a_panic_comes_back_as_the_callers_mapping_of_panicked() {
  let outcome: Result<(), String> = on_user_runtime(spawned(
    &Cancel::new(),
    OnDrop::Abort,
    WHAT,
    |error| format!("mapped: {error}"),
    |_| async { panic!("the work fails") },
  ));

  assert_eq!(outcome, Err(format!("mapped: the work panicked: {WHAT}")));
}

#[test]
fn a_value_and_an_error_of_the_work_come_back_unchanged() {
  let cancel = Cancel::new();

  let value = on_user_runtime(call(&cancel, OnDrop::Abort, |_| async { Ok(7) }));
  let error = on_user_runtime(call::<(), _>(&cancel, OnDrop::RunOn, |_| async {
    Err(IoError::Closed)
  }));

  assert!(matches!(value, Ok(7)), "{value:?}");
  assert!(matches!(error, Err(IoError::Closed)), "{error:?}");
}

/// Starts a call whose work signals once it runs, drops the call, and returns what the work reports afterwards.
///
/// # Examples
///
/// Shown in use by `a_dropped_call_runs_its_task_on_and_the_task_observes_its_child_cancel`.
fn dropped_mid_flight(on_drop: OnDrop) -> Result<&'static str, oneshot::error::RecvError> {
  let cancel = Cancel::new();
  let (started, running) = oneshot::channel::<()>();
  let (report, reported) = oneshot::channel::<&'static str>();

  on_user_runtime(async {
    let mut waiting = Box::pin(call(&cancel, on_drop, move |child| async move {
      let _ = started.send(());
      child.cancelled().await;

      let _ = report.send("observed its child cancel");

      Ok(())
    }));

    tokio::select! {
      biased;
      outcome = &mut waiting => panic!("the work never ends by itself, yet it gave {outcome:?}"),
      signal = running => assert!(signal.is_ok(), "the work starts"),
    }

    drop(waiting);

    timeout(PATIENCE, reported)
      .await
      .expect("the task either reports or is dropped in time")
  })
}

#[test]
fn a_dropped_call_runs_its_task_on_and_the_task_observes_its_child_cancel() {
  assert_eq!(dropped_mid_flight(OnDrop::RunOn), Ok("observed its child cancel"));
}

#[test]
fn a_dropped_call_aborts_its_task() {
  let (mut watcher, held) = oneshot::channel::<()>();
  let cancel = Cancel::new();

  let ended = on_user_runtime(async {
    let mut waiting = Box::pin(call(&cancel, OnDrop::Abort, move |_| async move {
      let _held = held;

      // It never checks its child: only the abort can end it.
      std::future::pending::<Outcome<()>>().await
    }));

    tokio::select! {
      biased;
      outcome = &mut waiting => panic!("the work never ends, yet it gave {outcome:?}"),
      () = tokio::task::yield_now() => {}
    }

    drop(waiting);

    timeout(PATIENCE, watcher.closed()).await
  });

  assert!(ended.is_ok(), "the aborted task dropped what it held");
}

#[test]
fn an_aborted_task_finds_its_child_cancel_fired_when_it_is_dropped() {
  /// Reports, when the task is dropped, whether its child cancel had fired.
  struct Watch(Cancel, Option<oneshot::Sender<bool>>);

  impl Drop for Watch {
    fn drop(&mut self) {
      if let Some(report) = self.1.take() {
        let _ = report.send(self.0.is_cancelled());
      }
    }
  }

  let cancel = Cancel::new();
  let (started, running) = oneshot::channel::<()>();
  let (report, reported) = oneshot::channel::<bool>();

  let fired = on_user_runtime(async {
    let mut waiting = Box::pin(call(&cancel, OnDrop::Abort, move |child| async move {
      let _watch = Watch(child, Some(report));
      let _ = started.send(());

      // It never checks its child: only the abort can end it.
      std::future::pending::<Outcome<()>>().await
    }));

    tokio::select! {
      biased;
      outcome = &mut waiting => panic!("the work never ends, yet it gave {outcome:?}"),
      signal = running => assert!(signal.is_ok(), "the work starts"),
    }

    drop(waiting);

    timeout(PATIENCE, reported).await
  });

  assert!(matches!(fired, Ok(Ok(true))), "{fired:?}");
  assert!(
    !cancel.is_cancelled(),
    "only the child fires, never the caller's cancel"
  );
}
