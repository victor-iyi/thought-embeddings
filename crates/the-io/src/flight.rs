//! [`Flight`]: work for one key runs once at a time, however many callers ask for it while it runs.

use std::collections::HashMap;
use std::fmt;
use std::future::Future;
use std::hash::Hash;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use futures_util::FutureExt as _;
use the_store::Cancel;
use tokio::sync::watch;

use crate::error::panic_message;
use crate::{IoError, try_runtime};

/// How a flight's work ended, as every waiter sees it.
#[derive(Clone)]
enum Ended<V> {
  /// It returned a value.
  Value(V),
  /// It panicked, with this message.
  Panicked(String),
}

/// One key's work in flight.
struct Entry<V> {
  /// Tells this entry from a later one of the same key.
  id: u64,
  /// The callers waiting for it.
  waiters: usize,
  /// The work's own cancel: fired when the last waiter leaves.
  own: Cancel,
  /// Set when the last waiter left: the cancelled work is winding down, and nobody may join it.
  abandoned: bool,
  /// Where the work's end is announced.
  ended: watch::Receiver<Option<Ended<V>>>,
}

/// The entries of a [`Flight`], and the next entry id.
struct Table<K, V> {
  /// Work in flight by key.
  entries: HashMap<K, Entry<V>>,
  /// The id the next entry gets.
  next: u64,
}

// No result is kept once the work ends: this joins callers to work in flight and is never a cache (the store is).
/// Single-flight: callers that ask for one key while its work runs share that one run.
///
/// The first caller of a key spawns the work on the runtime, with a cancel of its own that no caller holds. A waiter
/// that is cancelled or dropped only stops waiting; the work's cancel fires once every waiter is gone. The entry is
/// removed when the work ends, before the waiters wake, so it holds only work in flight. A caller that comes while a
/// cancelled run winds down waits for its end, then starts afresh: one key never has two runs at once.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
///
/// let flight = Arc::new(the_io::Flight::<&'static str, u32>::new());
/// let cancel = the_store::Cancel::new();
/// let shared = Arc::clone(&flight);
/// let task = cancel.clone();
/// let value = async move { shared.run("answer", &task, |_| async { 42 }).await };
///
/// assert_eq!(the_io::block_on(value, &cancel)??, 42);
/// assert_eq!(flight.in_flight(), 0, "nothing is kept once the work ends");
/// # Ok::<(), the_io::IoError>(())
/// ```
pub struct Flight<K, V> {
  /// The work in flight, shared with the tasks that run it.
  table: Arc<Mutex<Table<K, V>>>,
}

impl<K, V> fmt::Debug for Flight<K, V> {
  fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
    let in_flight = lock(&self.table).entries.len();

    formatter
      .debug_struct("Flight")
      .field("in_flight", &in_flight)
      .finish_non_exhaustive()
  }
}

impl<K: Eq + Hash + Clone + Send + 'static, V: Clone + Send + Sync + 'static> Default for Flight<K, V> {
  fn default() -> Self {
    Self::new()
  }
}

impl<K: Eq + Hash + Clone + Send + 'static, V: Clone + Send + Sync + 'static> Flight<K, V> {
  /// No work in flight.
  #[must_use]
  pub fn new() -> Self {
    Self {
      table: Arc::new(Mutex::new(Table {
        entries: HashMap::new(),
        next: 0,
      })),
    }
  }

  /// The value of `key`'s work: this caller's own run of `work`, or the run already in flight.
  ///
  /// `work` gets the run's own cancel, which fires only when every waiter is gone.
  ///
  /// # Errors
  ///
  /// [`IoError::Cancelled`] once `cancel` fires (the work goes on for the other waiters), [`IoError::Panicked`] if
  /// the work panics, [`IoError::Runtime`] if the runtime cannot start, [`IoError::Closed`] if the runtime dropped
  /// the work.
  pub async fn run<W, Fut>(&self, key: K, cancel: &Cancel, work: W) -> Result<V, IoError>
  where
    W: FnOnce(Cancel) -> Fut + Send + 'static,
    Fut: Future<Output = V> + Send + 'static,
  {
    let mut work = work;

    // A cancelled run of this key is winding down: wait for its end, then try again.
    let (mut ended, waiter) = loop {
      match self.join(key.clone(), work)? {
        Joined::Running(ended, waiter) => break (ended, waiter),
        Joined::Ending(id, mut ending, returned) => {
          work = returned;

          tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(IoError::Cancelled),
            gone = ending.wait_for(Option::is_some) => {
              // The runtime dropped the run before it announced an end: nothing else will remove its entry.
              if gone.is_err() {
                remove(&self.table, &key, id);
              }
            }
          }
        }
      }
    };

    let outcome = tokio::select! {
      biased;
      () = cancel.cancelled() => return Err(IoError::Cancelled),
      outcome = ended.wait_for(Option::is_some) => outcome.ok().and_then(|ended| ended.clone()),
    };

    drop(waiter);

    match outcome {
      Some(Ended::Value(value)) => Ok(value),
      Some(Ended::Panicked(what)) => Err(IoError::Panicked { what }),
      None => Err(IoError::Closed),
    }
  }

  /// How many keys have work in flight.
  #[must_use]
  pub fn in_flight(&self) -> usize {
    lock(&self.table).entries.len()
  }

  /// Joins `key`'s work in flight, or starts it; or, while a cancelled run of `key` winds down, hands `work` back.
  ///
  /// # Errors
  ///
  /// [`IoError::Runtime`] if the runtime cannot start.
  fn join<W, Fut>(&self, key: K, work: W) -> Result<Joined<K, V, W>, IoError>
  where
    W: FnOnce(Cancel) -> Fut + Send + 'static,
    Fut: Future<Output = V> + Send + 'static,
  {
    let runtime = try_runtime()?;
    let mut table = lock(&self.table);

    if let Some(entry) = table.entries.get_mut(&key) {
      if entry.abandoned {
        return Ok(Joined::Ending(entry.id, entry.ended.clone(), work));
      }

      entry.waiters += 1;
      let joined = Joined::Running(entry.ended.clone(), self.waiter(key, entry.id));

      return Ok(joined);
    }

    let id = table.next;
    table.next += 1;

    let own = Cancel::new();
    let (announce, ended) = watch::channel(None);

    table.entries.insert(
      key.clone(),
      Entry {
        id,
        waiters: 1,
        own: own.clone(),
        abandoned: false,
        ended: ended.clone(),
      },
    );
    drop(table);

    let waiter = self.waiter(key.clone(), id);

    // Made with the table unlocked: `work` is the caller's code. A caller arriving meanwhile joins the entry.
    let running = match catch_unwind(AssertUnwindSafe(|| work(own))) {
      Ok(running) => AssertUnwindSafe(running).catch_unwind(),
      Err(payload) => {
        remove(&self.table, &key, id);
        announce.send_replace(Some(Ended::Panicked(panic_message(&*payload))));

        return Ok(Joined::Running(ended, waiter));
      }
    };
    let table = Arc::clone(&self.table);

    runtime.spawn(async move {
      let end = match running.await {
        Ok(value) => Ended::Value(value),
        Err(payload) => Ended::Panicked(panic_message(&*payload)),
      };

      remove(&table, &key, id);
      announce.send_replace(Some(end));
    });

    Ok(Joined::Running(ended, waiter))
  }

  /// A waiter of entry `id` of `key`, leaving when dropped.
  fn waiter(&self, key: K, id: u64) -> Waiter<K, V> {
    Waiter {
      table: Arc::clone(&self.table),
      key,
      id,
    }
  }
}

/// What [`Flight::join`] found for a key.
enum Joined<K: Eq + Hash, V, W> {
  /// Work in flight this caller now waits for: where its end is announced, and this caller's place among the waiters.
  Running(watch::Receiver<Option<Ended<V>>>, Waiter<K, V>),
  /// A cancelled run still winding down: its entry id, where its end is announced, and the caller's work, unused.
  Ending(u64, watch::Receiver<Option<Ended<V>>>, W),
}

/// Removes entry `id` of `key`, if it is still there.
fn remove<K: Eq + Hash, V>(table: &Mutex<Table<K, V>>, key: &K, id: u64) {
  let mut table = lock(table);

  if table.entries.get(key).is_some_and(|entry| entry.id == id) {
    table.entries.remove(key);
  }
}

/// One caller's place among an entry's waiters: dropping it leaves, and the last to leave fires the work's cancel.
struct Waiter<K: Eq + Hash, V> {
  /// The table the entry is in.
  table: Arc<Mutex<Table<K, V>>>,
  /// The entry's key.
  key: K,
  /// The entry's id.
  id: u64,
}

impl<K: Eq + Hash, V> Drop for Waiter<K, V> {
  fn drop(&mut self) {
    let mut table = lock(&self.table);

    let Some(entry) = table.entries.get_mut(&self.key) else {
      return;
    };

    if entry.id != self.id {
      return;
    }

    entry.waiters -= 1;

    if entry.waiters == 0 {
      // Nobody waits any more: the work is told to stop. Its entry stays until it ends, so a later caller waits for
      // that end and then starts afresh, and the key never has two runs at once.
      entry.abandoned = true;
      let own = entry.own.clone();
      drop(table);

      own.cancel();
    }
  }
}

/// Locks `mutex`, taking its data even if a holder panicked: no user code runs under it.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
  mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests;
