//! The follow feed: a bounded queue a reader thread fills batch by batch, and one async waiter slot.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use the::store::Cancel;

use super::Read;
use crate::cancel::POLL;
use crate::runs::signal::Sender;

// Large enough that a reader rarely waits on a slow consumer, small enough that a stalled one holds little.
/// The most events waiting on a follower's queue; the reader waits when it is full.
pub(super) const QUEUE: usize = 1024;

/// What the consumer takes next.
pub(super) enum Taken {
  /// The next event.
  Event(Read),
  /// Nothing yet; more may come.
  Empty,
  /// The run ended and every event was taken.
  End,
  /// The reader failed, with its message, after every event before the failure was taken.
  Failed(String),
}

/// What the queue holds.
#[derive(Default)]
struct Held {
  /// The events not yet taken, in sequence order.
  items: VecDeque<Read>,
  /// Set once the reader ended: `Ok` when the run did, else its error.
  end: Option<Result<(), String>>,
  /// The one async waiter, rung once there is something to take.
  waiter: Option<Sender<()>>,
}

impl Held {
  /// The next thing to take, removing an event.
  fn take(&mut self) -> Taken {
    if let Some(read) = self.items.pop_front() {
      return Taken::Event(read);
    }

    match &self.end {
      None => Taken::Empty,
      Some(Ok(())) => Taken::End,
      Some(Err(message)) => Taken::Failed(message.clone()),
    }
  }
}

/// A run's new events on their way from its reader thread to the iterator.
#[derive(Default)]
pub(super) struct Queue {
  /// The events and the reader's end.
  held: Mutex<Held>,
  /// Rung when something was put in.
  ready: Condvar,
  /// Rung when an event was taken, for a reader waiting on a full queue.
  room: Condvar,
}

impl Queue {
  /// The queue, held.
  fn lock(&self) -> MutexGuard<'_, Held> {
    self.held.lock().unwrap_or_else(PoisonError::into_inner)
  }

  /// Wakes whoever waits for an event: the async waiter and a thread in [`Queue::wait`].
  ///
  /// The waiter is rung after the lock is let go.
  fn announce(&self, mut held: MutexGuard<'_, Held>) {
    let waiter = held.waiter.take();
    drop(held);

    self.ready.notify_all();

    if let Some(waiter) = waiter {
      waiter.send(());
    }
  }

  /// Puts one batch in, in order, and wakes the consumer once; waits while the queue is full, waking the consumer
  /// first. Whether the batch went in whole: `false` once `cancel` fired.
  pub(super) fn push(&self, batch: impl IntoIterator<Item = Read>, cancel: &Cancel) -> bool {
    let mut held = self.lock();
    let mut pushed = false;

    for read in batch {
      while held.items.len() >= QUEUE {
        if cancel.is_cancelled() {
          return false;
        }

        if pushed {
          self.announce(held);
          held = self.lock();
          pushed = false;

          continue;
        }

        held = self
          .room
          .wait_timeout(held, POLL)
          .unwrap_or_else(PoisonError::into_inner)
          .0;
      }

      held.items.push_back(read);
      pushed = true;
    }

    if pushed {
      self.announce(held);
    }

    true
  }

  /// Says the reader ended, with its error if it failed, and wakes the consumer.
  pub(super) fn finish(&self, end: Result<(), String>) {
    let mut held = self.lock();
    held.end = Some(end);

    self.announce(held);
  }

  /// Takes the next thing without waiting.
  pub(super) fn take(&self) -> Taken {
    let taken = self.lock().take();

    if matches!(taken, Taken::Event(_)) {
      self.room.notify_all();
    }

    taken
  }

  /// Takes the next thing, or registers `waiter` to be rung once there is one (giving back what is already there).
  pub(super) fn take_or_wait(&self, waiter: Sender<()>) -> Taken {
    let mut held = self.lock();
    let taken = held.take();

    match taken {
      Taken::Empty => held.waiter = Some(waiter),
      Taken::Event(_) => {
        drop(held);
        self.room.notify_all();
      }
      Taken::End | Taken::Failed(_) => {}
    }

    taken
  }

  /// Takes the next thing, waiting up to `limit` for one. Blocks: call it with the interpreter released.
  pub(super) fn wait(&self, limit: Duration) -> Taken {
    let held = self.lock();

    let (mut held, _) = self
      .ready
      .wait_timeout_while(held, limit, |held| held.items.is_empty() && held.end.is_none())
      .unwrap_or_else(PoisonError::into_inner);

    let taken = held.take();
    drop(held);

    if matches!(taken, Taken::Event(_)) {
      self.room.notify_all();
    }

    taken
  }
}
