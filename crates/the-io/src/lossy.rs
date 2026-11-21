//! [`LossyQueue`]: a bounded queue that never makes its producer wait; a push into a full queue is dropped and counted.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// A queue of at most `capacity` items, for producers that must never wait (a log record emitted on any thread).
///
/// Its lock is held for one push or one take, never while an item is handled. A push into a full queue drops the item
/// and counts it; [`LossyQueue::take`] hands back everything queued, in push order, and the count dropped since the
/// last take.
///
/// # Examples
///
/// ```
/// let queue = the_io::LossyQueue::new(2);
///
/// assert!(queue.push(1));
/// assert!(queue.push(2));
/// assert!(!queue.push(3), "the queue is full");
/// assert_eq!(queue.take(), (vec![1, 2], 1));
/// assert!(queue.is_empty());
/// assert_eq!(queue.take(), (Vec::new(), 0));
/// ```
#[derive(Debug)]
pub struct LossyQueue<T> {
  /// The items queued, oldest first.
  items: Mutex<VecDeque<T>>,
  /// The most items queued at once.
  capacity: usize,
  /// Items dropped since the last take.
  dropped: AtomicU64,
}

impl<T> LossyQueue<T> {
  /// An empty queue that holds at most `capacity` items; a capacity of 0 drops every push.
  #[must_use]
  pub fn new(capacity: usize) -> Self {
    Self {
      items: Mutex::new(VecDeque::with_capacity(capacity)),
      capacity,
      dropped: AtomicU64::new(0),
    }
  }

  /// The queue, its lock held; a panic in another holder leaves the items as they were.
  fn items(&self) -> MutexGuard<'_, VecDeque<T>> {
    self.items.lock().unwrap_or_else(PoisonError::into_inner)
  }

  /// Queues `item`; `false` when the queue was full, `item` then dropped and counted.
  pub fn push(&self, item: T) -> bool {
    let mut items = self.items();

    if items.len() >= self.capacity {
      drop(items);
      self.dropped.fetch_add(1, Ordering::Relaxed);

      return false;
    }

    items.push_back(item);

    true
  }

  /// Whether nothing is queued and nothing was dropped since the last take: a take would hand back nothing.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.dropped.load(Ordering::Relaxed) == 0 && self.items().is_empty()
  }

  /// Every item queued, in push order, and how many were dropped since the last take; both start again from empty.
  pub fn take(&self) -> (Vec<T>, u64) {
    let taken: Vec<T> = self.items().drain(..).collect();
    let dropped = self.dropped.swap(0, Ordering::Relaxed);

    (taken, dropped)
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The capacity the Python binding gives its log queue.
  const CAPACITY: usize = 4096;

  /// Pushes past the capacity.
  const OVER: usize = 10;

  #[test]
  fn a_full_queue_drops_and_counts() {
    let queue = LossyQueue::new(CAPACITY);

    let accepted: Vec<bool> = (0..CAPACITY + OVER).map(|item| queue.push(item)).collect();

    assert!(accepted[..CAPACITY].iter().all(|&kept| kept), "the first pushes fit");
    assert!(accepted[CAPACITY..].iter().all(|&kept| !kept), "the rest are dropped");

    let (taken, dropped) = queue.take();

    assert_eq!(
      taken,
      (0..CAPACITY).collect::<Vec<_>>(),
      "the kept items, in push order"
    );
    assert_eq!(dropped, OVER as u64);
    assert_eq!(queue.take(), (Vec::new(), 0), "a second take finds nothing and no drop");
  }
}
