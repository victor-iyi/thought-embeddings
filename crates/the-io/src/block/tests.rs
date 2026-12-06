//! `block_on`: where it runs the future, what a cancel does, where it refuses, and how a panic comes back.

use std::sync::atomic::Ordering;

use the_store::io::{Lane, pool};

use super::*;
use crate::testing::{DropFlag, SHORT, user_runtime};

#[test]
fn block_on_runs_the_future_on_a_the_io_thread() -> Result<(), IoError> {
  let name = block_on(
    async { std::thread::current().name().map(str::to_owned) },
    &Cancel::new(),
  )?;

  assert_eq!(name.as_deref(), Some("the-io"));

  Ok(())
}

#[test]
fn a_cancel_aborts_a_future_that_never_checks() {
  let cancel = Cancel::new();
  let (dropped, flag) = DropFlag::new();
  let pending = async move {
    let _flag = flag;
    std::future::pending::<()>().await;
  };

  let result = std::thread::scope(|scope| {
    scope.spawn(|| {
      std::thread::sleep(SHORT);
      cancel.cancel();
    });

    block_on(pending, &cancel)
  });

  assert!(matches!(result, Err(IoError::Cancelled)), "{result:?}");
  assert!(
    dropped.load(Ordering::SeqCst),
    "the future was dropped before `block_on` returned"
  );
}

#[test]
fn block_on_on_a_the_io_thread_is_refused() -> Result<(), IoError> {
  let inner = block_on(async { block_on(async {}, &Cancel::new()) }, &Cancel::new())?;

  assert!(matches!(inner, Err(IoError::SyncInsideRuntime { .. })), "{inner:?}");

  Ok(())
}

#[test]
fn block_on_on_any_rayon_worker_is_refused() -> std::io::Result<()> {
  let refused = |result: Result<(), IoError>| matches!(result, Err(IoError::SyncOnWorker { .. }));
  let attempt = || block_on(async {}, &Cancel::new());

  let built = rayon::ThreadPoolBuilder::new()
    .num_threads(1)
    .build()
    .map_err(std::io::Error::other)?;

  assert!(refused(rayon::scope(|_| attempt())), "the global pool");
  assert!(refused(built.install(attempt)), "a pool of the caller's");
  assert!(refused(pool(Lane::Leaf).install(attempt)), "the leaf lane");
  assert!(refused(pool(Lane::Call).install(attempt)), "the call lane");
  assert!(refused(the_store::apart(attempt)?), "inside `apart`");
  assert!(attempt().is_ok(), "the test's own thread is no worker");

  Ok(())
}

#[test]
#[expect(
  clippy::disallowed_methods,
  reason = "stands for a user's program, which waits on its own runtime"
)]
fn block_on_from_a_user_runtime_and_its_blocking_thread_works() {
  let runtime = user_runtime();

  let (inline, blocking) = runtime.block_on(async {
    let inline = block_on(async { 1 }, &Cancel::new());
    let blocking = tokio::task::spawn_blocking(|| block_on(async { 2 }, &Cancel::new())).await;

    (inline, blocking)
  });

  assert_eq!(inline.ok(), Some(1), "a caller's runtime thread");
  assert_eq!(blocking.ok().and_then(Result::ok), Some(2), "its blocking thread");
}

#[test]
fn a_panicking_future_is_a_typed_error() {
  let result = block_on(async { panic!("the future gave up") }, &Cancel::new());

  assert!(
    matches!(&result, Err(IoError::Panicked { what }) if what == "the future gave up"),
    "{result:?}"
  );

  let owned = block_on(async { std::panic::panic_any(7_u8) }, &Cancel::new());

  assert!(
    matches!(&owned, Err(IoError::Panicked { what }) if what == "a panic with no message"),
    "{owned:?}"
  );
}

#[test]
fn instead_renames_only_the_thread_refusals() {
  let name = "`fetch_async`";

  assert!(matches!(
    IoError::SyncInsideRuntime { use_instead: ASYNC_FORM }.instead(name),
    IoError::SyncInsideRuntime { use_instead } if use_instead == name
  ));
  assert!(matches!(
    IoError::SyncOnWorker { use_instead: ASYNC_FORM }.instead(name),
    IoError::SyncOnWorker { use_instead } if use_instead == name
  ));
  assert!(matches!(IoError::Cancelled.instead(name), IoError::Cancelled));
  assert!(matches!(IoError::Closed.instead(name), IoError::Closed));
  assert!(matches!(IoError::Forked.instead(name), IoError::Forked));
  assert!(matches!(
    IoError::Panicked { what: "x".into() }.instead(name),
    IoError::Panicked { what } if what == "x"
  ));
  assert!(
    IoError::SyncOnWorker {
      use_instead: ASYNC_FORM
    }
    .to_string()
    .contains(ASYNC_FORM)
  );
}
