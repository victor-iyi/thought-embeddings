//! The one thread that watches every awaited run no job of this process trains, `the-await-run`.
//!
//! An awaited run trained elsewhere is registered here with the sending end of its await, by its Task once admitted,
//! so the table holds at most [`TASKS`](crate::task::TASKS) waiters. Every [`WATCH_TICK`] (sooner when a waiter is
//! registered or given up) the thread reads each run's listing summary, as `Run.wait()` does, and sends the state once
//! the run stops moving. It starts with the first such await and exits when its table is empty; the next await starts
//! it again. It never attaches to the interpreter.

use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use the::runs::list::State;
use the::store::io::PerProcess;
use the::store::{Cancel, Key, Store};

use super::run::moving;
use super::signal::Sender;
use super::{state_name, to_py_runs};

/// How often the `the-await-run` thread polls its followers while its table does not change.
pub(crate) const WATCH_TICK: Duration = crate::cancel::POLL;

/// The watcher of this process; a forked child builds its own.
static WATCHER: PerProcess<Watcher> = PerProcess::new();

/// One awaited run, and the await to answer.
struct Waiter {
  /// The store the run lives in.
  store: Store,
  /// The run.
  key: Key,
  /// The await's token: once fired, nobody waits.
  cancel: Cancel,
  /// Where the state goes, until it is sent.
  sender: Option<Sender<PyResult<String>>>,
}

/// What the thread watches.
#[derive(Default)]
struct Table {
  /// The awaited runs not yet answered.
  waiters: Vec<Waiter>,
  /// Whether the thread runs.
  running: bool,
  /// Whether a waiter came or went since the thread last looked.
  changed: bool,
}

/// The table and the bell that wakes the thread.
#[derive(Default)]
struct Watcher {
  /// The awaited runs.
  table: Mutex<Table>,
  /// Rung when the table changes.
  rung: Condvar,
}

/// The watcher of this process.
fn watcher() -> &'static Watcher {
  match WATCHER.get_or_try_init(|| Ok::<_, std::convert::Infallible>(Watcher::default())) {
    Ok(watcher) => watcher,
    Err(never) => match never {},
  }
}

/// The table, held.
fn lock(watcher: &Watcher) -> MutexGuard<'_, Table> {
  watcher.table.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Answers `sender` with the state of `key` in `store` once the run stops moving, or drops it once `cancel` fires.
///
/// # Errors
///
/// `RuntimeError` when the watching thread cannot start.
pub(crate) fn watch(store: Store, key: Key, cancel: Cancel, sender: Sender<PyResult<String>>) -> PyResult<()> {
  let watcher = watcher();
  let mut table = lock(watcher);

  table.waiters.push(Waiter {
    store,
    key,
    cancel,
    sender: Some(sender),
  });
  table.changed = true;

  // Started under the lock, and it exits only under the lock with the table empty: no await is left unwatched.
  if !table.running {
    let started = std::thread::Builder::new()
      .name("the-await-run".to_owned())
      .spawn(move || run(watcher));

    if let Err(error) = started {
      table.waiters.pop();

      return Err(PyRuntimeError::new_err(format!(
        "cannot start the await-run thread: {error}"
      )));
    }

    table.running = true;
  }

  drop(table);
  watcher.rung.notify_all();

  Ok(())
}

/// Wakes the thread now, so a waiter given up leaves the table at once rather than at the next tick.
pub(crate) fn wake() {
  let watcher = watcher();
  lock(watcher).changed = true;

  watcher.rung.notify_all();
}

/// The thread: a pass over every waiter, then a wait for a change or the next tick; it ends with the table empty.
fn run(watcher: &'static Watcher) {
  loop {
    let mut pass = {
      let mut table = lock(watcher);

      if table.waiters.is_empty() {
        table.running = false;

        return;
      }

      table.changed = false;

      std::mem::take(&mut table.waiters)
    };

    // Each waiter reads its own run's files: the table's lock is not held meanwhile.
    pass.retain_mut(|waiter| !settled(waiter));

    let mut table = lock(watcher);
    pass.append(&mut table.waiters);
    table.waiters = pass;

    if table.waiters.is_empty() {
      table.running = false;

      return;
    }

    if !table.changed {
      drop(
        watcher
          .rung
          .wait_timeout_while(table, WATCH_TICK, |table| !table.changed)
          .unwrap_or_else(PoisonError::into_inner),
      );
    }
  }
}

/// Looks at one waiter: whether it is done with, answered or given up.
fn settled(waiter: &mut Waiter) -> bool {
  if waiter.cancel.is_cancelled() {
    return true;
  }

  // The listing's few files, never the run's log: liveness is all a waiter needs.
  let answer = match the::runs::list::summary(&waiter.store, &waiter.key) {
    Ok(summary) => {
      let state = summary.map_or(State::Pending, |summary| summary.state);

      if moving(state) {
        return false;
      }

      Ok(state_name(state))
    }
    Err(error) => Err(to_py_runs(error)),
  };

  if let Some(sender) = waiter.sender.take() {
    sender.send(answer);
  }

  true
}
