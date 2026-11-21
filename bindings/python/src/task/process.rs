//! The state a process keeps for its Tasks, its queued log records and its exit; a forked child builds its own.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use pyo3::prelude::*;
use the::io::LossyQueue;
use the::store::io::{PerProcess, Permit, Permits};
use the::store::{Cancel, Store};

use super::{Body, Deliver, TASKS};
use crate::logging::{LOG_QUEUE, Queued};
use crate::runs::job::Job;

/// The process state, per [`PerProcess`]: a forked child builds its own.
static PROCESS: PerProcess<Process> = PerProcess::new();

/// A Task the completer has yet to deliver: the loop it was started on, its two futures and its `Cancel`.
pub(super) struct Live {
  /// The call's name, for the log.
  pub(super) what: &'static str,
  /// The loop the futures belong to.
  pub(super) event_loop: Py<PyAny>,
  /// Resolved with the call's value or error.
  pub(super) result: Py<PyAny>,
  /// Resolved once the job has stopped.
  pub(super) stopped: Py<PyAny>,
  /// The token the job runs on.
  pub(super) cancel: Cancel,
}

/// A finished job on its way to the completer.
pub(super) struct Done {
  /// The Task's slot in the live table.
  pub(super) slot: u64,
  /// The job's value, or its error.
  pub(super) outcome: PyResult<Deliver>,
  /// The Task's admission, given back once the delivery is scheduled.
  pub(super) permit: Permit<'static>,
}

/// A body handed to a Task thread, with both permits it runs under.
pub(super) struct Work {
  /// The Task's slot in the live table.
  pub(super) slot: u64,
  /// The token the body runs on.
  pub(super) cancel: Cancel,
  /// The call's work.
  pub(super) body: Body,
  /// The Task's admission.
  pub(super) admitted: Permit<'static>,
  /// The Task thread's admission, given back once the thread is idle again.
  pub(super) thread: Permit<'static>,
}

/// The Task threads: the idle ones, each waiting on its own inbox, and how many were ever started.
#[derive(Default)]
pub(super) struct Pool {
  /// The inboxes of the threads that wait for work.
  pub(super) idle: Vec<Sender<Work>>,
  /// Threads started in this process.
  pub(super) started: usize,
}

/// The training jobs the exit hook stops and waits for, and the stores they publish from.
#[derive(Default)]
pub(super) struct Watched {
  /// The jobs, an ended one dropped at the next watch.
  pub(super) jobs: Vec<Arc<Job>>,
  /// One handle per distinct store root.
  pub(super) stores: Vec<Store>,
}

/// Everything a process keeps for its Tasks, its queued log records and its exit.
pub(crate) struct Process {
  /// Admission of Tasks: [`TASKS`].
  pub(super) tasks: Permits,
  /// Admission of Task-thread bodies: one per core.
  pub(super) threads: Permits,
  /// The Tasks not yet delivered, by slot.
  pub(super) live: Mutex<HashMap<u64, Live>>,
  /// Rung whenever a Task leaves the live table.
  pub(super) emptied: Condvar,
  /// The next slot.
  pub(super) next: AtomicU64,
  /// The completion queue, of capacity [`TASKS`].
  pub(super) done: SyncSender<Done>,
  /// Its receiving end, until the completer takes it.
  pub(super) inbox: Mutex<Option<Receiver<Done>>>,
  /// Whether the completer has started.
  pub(super) completer: AtomicBool,
  /// The Task threads.
  pub(super) pool: Mutex<Pool>,
  /// Log records of the threads that do not attach, for [`drain`].
  pub(crate) logs: LossyQueue<Queued>,
  /// The watched training jobs.
  pub(super) watched: Mutex<Watched>,
  /// Whether the exit hook is registered.
  pub(super) hooked: AtomicBool,
  /// Whether the exit hook has run.
  pub(super) closed: AtomicBool,
  /// Whether a dropped result was already warned about.
  pub(super) warned: AtomicBool,
}

impl Process {
  /// A fresh state: nothing live, no thread started.
  pub(super) fn new() -> Self {
    let (done, inbox) = mpsc::sync_channel(TASKS);
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);

    Self {
      tasks: Permits::new(TASKS),
      threads: Permits::new(cores),
      live: Mutex::new(HashMap::new()),
      emptied: Condvar::new(),
      next: AtomicU64::new(0),
      done,
      inbox: Mutex::new(Some(inbox)),
      completer: AtomicBool::new(false),
      pool: Mutex::new(Pool::default()),
      logs: LossyQueue::new(LOG_QUEUE),
      watched: Mutex::new(Watched::default()),
      hooked: AtomicBool::new(false),
      closed: AtomicBool::new(false),
      warned: AtomicBool::new(false),
    }
  }

  /// Whether a Task is live or a watched job runs: the completer then forwards queued records on its tick.
  pub(super) fn busy(&self) -> bool {
    !lock(&self.live).is_empty() || lock(&self.watched).jobs.iter().any(|job| !job.has_ended())
  }
}

/// The state of this process, built on first use (and built again in a forked child).
pub(crate) fn process() -> &'static Process {
  match PROCESS.get_or_try_init(|| Ok::<_, Infallible>(Process::new())) {
    Ok(process) => process,
    Err(never) => match never {},
  }
}

/// `mutex`, held; a panic in another holder leaves the value as it was.
pub(super) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
  mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
