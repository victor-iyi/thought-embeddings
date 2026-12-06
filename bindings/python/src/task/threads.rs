//! The Task threads: plain threads started on demand, at most one busy per core, kept for the process's life.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::mpsc::{self, Receiver, Sender};

use pyo3::exceptions::PyRuntimeError;

use super::completer::complete;
use super::process::{Process, Work, lock};

/// Hands `work` to an idle Task thread, or to a new one when none is idle.
///
/// At most one thread per core is ever busy, since `work` holds a thread permit, and a thread is idle again before
/// it gives its permit back; so a thread starts only when every one started is busy.
pub(super) fn hand(process: &'static Process, mut work: Work) {
  loop {
    let idle = lock(&process.pool).idle.pop();

    let Some(thread) = idle else {
      break;
    };

    match thread.send(work) {
      Ok(()) => return,
      // That thread is gone; try the next.
      Err(returned) => work = returned.0,
    }
  }

  let index = {
    let mut pool = lock(&process.pool);
    pool.started += 1;

    pool.started
  };
  let (sender, receiver) = mpsc::channel();
  let again = sender.clone();

  let started = std::thread::Builder::new()
    .name(format!("the-task {index}"))
    .spawn(move || task_thread(process, &receiver, &again));

  match started {
    Ok(_) => {
      if let Err(returned) = sender.send(work) {
        fail(process, returned.0, "the Task thread stopped before its first body");
      }
    }
    Err(error) => {
      lock(&process.pool).started -= 1;
      fail(process, work, &format!("cannot start a Task thread: {error}"));
    }
  }
}

/// Delivers `message` as the Task's error instead of running its body.
pub(super) fn fail(process: &'static Process, work: Work, message: &str) {
  let Work {
    slot, admitted, thread, ..
  } = work;

  complete(
    process,
    slot,
    Err(PyRuntimeError::new_err(message.to_owned())),
    admitted,
  );
  drop(thread);
}

/// A Task thread: runs each body it is handed, delivers its outcome, and waits for the next while idle.
pub(super) fn task_thread(process: &'static Process, inbox: &Receiver<Work>, mine: &Sender<Work>) {
  while let Ok(work) = inbox.recv() {
    let Work {
      slot,
      cancel,
      body,
      admitted,
      thread,
    } = work;

    let outcome = catch_unwind(AssertUnwindSafe(|| body(&cancel)))
      .unwrap_or_else(|_| Err(PyRuntimeError::new_err("the Task's body panicked")));

    complete(process, slot, outcome, admitted);

    // Idle again before the permit goes back, so the next body finds this thread rather than starting one.
    lock(&process.pool).idle.push(mine.clone());
    drop(thread);
  }
}
