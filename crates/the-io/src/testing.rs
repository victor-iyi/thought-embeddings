//! What the crate's unit tests share: a caller's own runtime, a drop flag, and the auto traits of every future.

use std::future::Future;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use the_store::Cancel;
use the_store::io::{Lane, Permits};

use crate::{Flight, IoError, blocking, compute, ordered};

/// A short wait: long enough that work started before it has begun, short enough to keep tests quick.
pub(crate) const SHORT: Duration = Duration::from_millis(20);

/// How long a test waits for something that must happen before it calls it lost.
pub(crate) const PATIENCE: Duration = Duration::from_secs(30);

/// A caller's own single-threaded runtime, with timers, the way a user's program would run one.
#[expect(
  clippy::disallowed_methods,
  reason = "stands for a user's program, which builds a runtime of its own"
)]
pub(crate) fn user_runtime() -> tokio::runtime::Runtime {
  tokio::runtime::Builder::new_current_thread()
    .enable_all()
    .build()
    .expect("a current-thread runtime builds")
}

/// Runs `future` to its end on a caller's own runtime.
#[expect(
  clippy::disallowed_methods,
  reason = "stands for a user's program, which waits on its own runtime"
)]
pub(crate) fn on_user_runtime<F: Future>(future: F) -> F::Output {
  user_runtime().block_on(future)
}

/// Sets its flag when dropped: tells whether a future (or what it captured) was dropped.
pub(crate) struct DropFlag(pub(crate) Arc<AtomicBool>);

impl DropFlag {
  /// A flag not yet set, and the guard that sets it.
  pub(crate) fn new() -> (Arc<AtomicBool>, Self) {
    let flag = Arc::new(AtomicBool::new(false));

    (Arc::clone(&flag), Self(flag))
  }
}

impl Drop for DropFlag {
  fn drop(&mut self) {
    self.0.store(true, Ordering::SeqCst);
  }
}

/// Compiles only when `T` is `Send` and `'static`.
fn send_static<T: Send + 'static>(_: &T) {}

/// Compiles only when `T` is `Send`.
fn send<T: Send>(_: &T) {}

#[test]
fn every_future_is_send_and_the_bridges_are_static() {
  let cancel = Cancel::new();
  cancel.cancel();

  send_static(&compute(None, &cancel, |_| 1));
  send_static(&blocking(Lane::Leaf, &cancel, |_| 1));
  send_static(&cancel.cancelled());

  let limit = NonZeroUsize::MIN;
  send(&ordered(
    1,
    limit,
    cancel.clone(),
    |i, _| async move { Ok::<_, IoError>(i) },
  ));

  let flight = Flight::<u8, u8>::new();
  send(&flight.run(1, &cancel, |_| async { 1 }));

  let permits = Permits::new(1);
  send(&permits.acquire());
}
