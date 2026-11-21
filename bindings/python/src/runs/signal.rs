//! A value sent once from a plain thread to a future on the async runtime: stored, then rung through a child of the
//! waiter's [`Cancel`], so the waiting future parks no thread and ends when that `Cancel` fires.

use std::sync::{Arc, Mutex, PoisonError};

use the::store::Cancel;

/// What both ends share: the value once sent, and the bell that wakes the receiver.
struct Shared<T> {
  /// The value, once sent; taken by the receiver.
  value: Mutex<Option<T>>,
  /// Rung once the value is in, the sender is gone, or the waiter's `Cancel` fired.
  rung: Cancel,
}

/// The sending end: [`Sender::send`] once, or drop it to end the wait with nothing.
pub(crate) struct Sender<T> {
  /// The shared state.
  shared: Arc<Shared<T>>,
}

/// The receiving end: [`Receiver::recv`] waits for the value without holding a thread.
pub(crate) struct Receiver<T> {
  /// The shared state.
  shared: Arc<Shared<T>>,
}

/// A sender and a receiver whose wait also ends when `cancel` fires.
pub(crate) fn oneshot<T>(cancel: &Cancel) -> (Sender<T>, Receiver<T>) {
  let shared = Arc::new(Shared {
    value: Mutex::new(None),
    rung: cancel.child(),
  });

  (
    Sender {
      shared: Arc::clone(&shared),
    },
    Receiver { shared },
  )
}

impl<T> Sender<T> {
  /// Hands `value` to the receiver and wakes it.
  pub(crate) fn send(self, value: T) {
    *self.shared.value.lock().unwrap_or_else(PoisonError::into_inner) = Some(value);
    self.shared.rung.cancel();
  }

  /// Whether the wait has already ended: the waiter's `Cancel` fired, so nobody takes a value.
  pub(crate) fn is_closed(&self) -> bool {
    self.shared.rung.is_cancelled()
  }
}

impl<T> Drop for Sender<T> {
  fn drop(&mut self) {
    self.shared.rung.cancel();
  }
}

impl<T> Receiver<T> {
  /// The value, once sent; `None` when the sender went without sending or the waiter's `Cancel` fired first.
  pub(crate) async fn recv(self) -> Option<T> {
    self.shared.rung.cancelled().await;

    self.shared.value.lock().unwrap_or_else(PoisonError::into_inner).take()
  }
}
