//! The jobs of one server: a bounded list, oldest first, of the queued, the running and the newest finished, each with
//! its output ring. Training jobs share the slots of the usable devices and every other job a few slots of its own,
//! so a quick check never waits behind a long run. Every change happens under one lock held for a few field writes
//! or the scan of one chunk of output, never across a wait.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

use the_runs::list::State;
use the_store::{Cancel, Key};

use super::action::{Group, Planned};
use super::job::{JobId, JobState, JobView, LogRead, Ring};
use super::{FINISHED, Kind, LOG_BYTES, QUEUED};

mod entry;

use entry::Entry;

/// How a paused job was paused, so it is resumed the same way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PausedBy {
  /// Its run's own control: the trainer parked, asked from here or from anywhere else.
  Run,
  /// SIGSTOP to its process group.
  Signal,
}

/// What a control of a job needs to know of it, read under the lock and acted on outside it.
#[derive(Clone, Debug)]
pub(crate) struct Handle {
  /// Its id.
  pub(crate) id: JobId,
  /// Its state.
  pub(crate) state: JobState,
  /// Its process id.
  pub(crate) pid: Option<u32>,
  /// The run it trains, once known.
  pub(crate) run: Option<Key>,
  /// How it was paused.
  pub(crate) paused_by: Option<PausedBy>,
  /// Whether a cancel was asked already.
  pub(crate) cancel_asked: bool,
  /// Fired to kill its process.
  pub(crate) kill: Cancel,
}

/// Why a job was not admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refused {
  /// The server is stopping: it starts no job.
  Closed,
  /// [`QUEUED`] jobs wait already.
  Full,
}

/// Whether a job of `kind` takes a device, and so one of the training slots.
const fn trains(kind: Kind) -> bool {
  matches!(kind.group(), Group::Train)
}

/// What the list holds.
#[derive(Debug, Default)]
struct Inner {
  /// The jobs made so far, for the next id.
  made: u64,
  /// The jobs, oldest first.
  jobs: VecDeque<Entry>,
  /// Set when the server stops: no job is admitted again.
  closed: bool,
}

impl Inner {
  /// Job `id`.
  fn find(&mut self, id: &str) -> Option<&mut Entry> {
    self.jobs.iter_mut().find(|entry| entry.view.id == id)
  }

  /// How many jobs, training ones when `training` and the others otherwise, are in a state `matches` keeps.
  fn count(&self, training: bool, matches: impl Fn(JobState) -> bool) -> usize {
    self
      .jobs
      .iter()
      .filter(|entry| trains(entry.view.kind) == training && matches(entry.view.state))
      .count()
  }

  /// The slots the running jobs that train when `training`, else the others, take.
  fn taken(&self, training: bool) -> usize {
    self
      .jobs
      .iter()
      .filter(|entry| trains(entry.view.kind) == training && entry.view.state.active())
      .map(|entry| entry.slots)
      .sum()
  }

  /// How many jobs wait, of both kinds.
  fn queued(&self) -> usize {
    self
      .jobs
      .iter()
      .filter(|entry| entry.view.state == JobState::Queued)
      .count()
  }

  /// Forgets the oldest finished jobs past [`FINISHED`].
  fn prune(&mut self) {
    let finished = self.jobs.iter().filter(|entry| entry.view.state.finished()).count();
    let mut over = finished.saturating_sub(FINISHED);

    self.jobs.retain(|entry| {
      if over > 0 && entry.view.state.finished() {
        over -= 1;
        return false;
      }

      true
    });
  }
}

/// A job just admitted: its view, and whether it starts now.
#[derive(Debug)]
pub(crate) struct Admitted {
  /// The job.
  pub(crate) view: JobView,
  /// Whether a slot was free, so it starts now.
  pub(crate) start: bool,
}

/// A job to start: its id, its arguments and its kill switch.
#[derive(Debug)]
pub(crate) struct Start {
  /// Its id.
  pub(crate) id: JobId,
  /// The arguments after the binary and its `--store`.
  pub(crate) args: Vec<String>,
  /// Fired to kill its process.
  pub(crate) kill: Cancel,
  /// Whether it trains one run, whose state it then follows.
  pub(crate) trains_one_run: bool,
}

/// The jobs of one server: at most `trainers` training jobs and `others` other jobs running at once.
#[derive(Debug)]
pub(crate) struct Jobs {
  /// The list.
  inner: Mutex<Inner>,
  /// The most training jobs running at once.
  trainers: usize,
  /// The most other jobs running at once.
  others: usize,
}

impl Jobs {
  /// No job yet; at most `trainers` training jobs and `others` other jobs at once (at least one each).
  pub(crate) fn new(trainers: usize, others: usize) -> Self {
    Self {
      inner: Mutex::new(Inner::default()),
      trainers: trainers.max(1),
      others: others.max(1),
    }
  }

  /// The most jobs running at once, of both kinds.
  pub(crate) const fn limit(&self) -> usize {
    self.trainers + self.others
  }

  /// The most training jobs running at once, and the most others.
  pub(crate) const fn limits(&self) -> (usize, usize) {
    (self.trainers, self.others)
  }

  /// The slots for jobs that train when `training`, else for the others.
  const fn slots(&self, training: bool) -> usize {
    if training { self.trainers } else { self.others }
  }

  /// Admits `planned` as a new job: running when a slot of its kind is free and none of its kind waits, else queued.
  ///
  /// # Errors
  ///
  /// [`Refused::Closed`] once the server stops, [`Refused::Full`] when [`QUEUED`] jobs wait already.
  pub(crate) fn admit(&self, planned: Planned, argv: Vec<String>) -> Result<Admitted, Refused> {
    let mut inner = crate::locked(&self.inner);

    if inner.closed {
      return Err(Refused::Closed);
    }

    let training = trains(planned.kind);
    let slots = planned.slots.clamp(1, self.slots(training));
    let start = inner.taken(training) + slots <= self.slots(training)
      && inner.count(training, |state| state == JobState::Queued) == 0;

    if !start && inner.queued() >= QUEUED {
      return Err(Refused::Full);
    }

    inner.made += 1;
    let view = JobView {
      id: JobId::nth(inner.made),
      kind: planned.kind,
      group: planned.kind.group(),
      label: planned.label,
      argv,
      state: if start { JobState::Running } else { JobState::Queued },
      pid: None,
      started_unix_ms: if start { the_store::now_unix_ms() } else { 0 },
      ended_unix_ms: None,
      exit_code: None,
      run: planned.run,
      paused_ms: 0,
      log_bytes: 0,
    };

    inner.jobs.push_back(Entry {
      view: view.clone(),
      args: planned.args,
      log: Ring::new(LOG_BYTES),
      sent: 0,
      paused_by: None,
      cancel_asked: false,
      kill: Cancel::new(),
      carry: Vec::new(),
      slots,
      paused_since: None,
      controlled: None,
    });
    inner.prune();

    Ok(Admitted { view, start })
  }

  /// What starting job `id` needs, `None` when it is gone.
  pub(crate) fn start_of(&self, id: &JobId) -> Option<Start> {
    let mut inner = crate::locked(&self.inner);
    let entry = inner.find(id)?;

    Some(Start {
      id: id.clone(),
      args: entry.args.clone(),
      kill: entry.kill.clone(),
      trains_one_run: entry.view.kind.trains_one_run(),
    })
  }

  /// The oldest queued job whose kind has a free slot, moved to running.
  pub(crate) fn next_queued(&self) -> Option<JobId> {
    let mut inner = crate::locked(&self.inner);
    let free = [false, true].map(|training| self.slots(training) - inner.taken(training).min(self.slots(training)));

    // The oldest waiting job of each kind starts when its slots are free; a younger one never passes it.
    let entry = inner
      .jobs
      .iter_mut()
      .filter(|entry| entry.view.state == JobState::Queued)
      .scan([false, false], |seen, entry| {
        let kind = usize::from(trains(entry.view.kind));
        let first = !seen[kind];
        seen[kind] = true;

        Some((first, entry))
      })
      .find(|(first, entry)| *first && entry.slots <= free[usize::from(trains(entry.view.kind))])
      .map(|(_, entry)| entry)?;
    entry.view.state = JobState::Running;
    entry.view.started_unix_ms = the_store::now_unix_ms();

    Some(entry.view.id.clone())
  }

  /// Job `id`'s process started as `pid`.
  pub(crate) fn started(&self, id: &str, pid: Option<u32>) {
    if let Some(entry) = crate::locked(&self.inner).find(id) {
      entry.view.pid = pid;
    }
  }

  /// Job `id` ended: `exit_code` when it exited with one. A job cancelled ends `cancelled` whatever its status.
  pub(crate) fn ended(&self, id: &str, exit_code: Option<i32>) {
    let mut inner = crate::locked(&self.inner);

    if let Some(entry) = inner.find(id) {
      entry.unpause();
      entry.view.state = match exit_code {
        _ if entry.cancel_asked => JobState::Cancelled,
        Some(0) => JobState::Succeeded,
        _ => JobState::Failed,
      };
      entry.view.pid = None;
      entry.view.exit_code = exit_code;
      entry.view.ended_unix_ms = Some(the_store::now_unix_ms());
      entry.carry = Vec::new();
      entry.log.shrink();
    }

    inner.prune();
  }

  /// Appends `bytes` to job `id`'s output; whether they named the run it trains, unknown till now.
  pub(crate) fn append(&self, id: &str, bytes: &[u8]) -> bool {
    let mut inner = crate::locked(&self.inner);
    let Some(entry) = inner.find(id) else {
      return false;
    };
    entry.log.push(bytes);

    entry.learn_run(bytes)
  }

  /// The new end of job `id`'s output, marked announced; `None` when nothing came since the last announcement.
  pub(crate) fn unsent(&self, id: &str) -> Option<u64> {
    let mut inner = crate::locked(&self.inner);
    let entry = inner.find(id)?;
    let end = entry.log.end();

    if entry.sent >= end {
      return None;
    }

    entry.sent = end;

    Some(end)
  }

  /// Job `id`'s output from offset `from`, at most `max` bytes.
  pub(crate) fn log(&self, id: &str, from: u64, max: usize) -> Option<LogRead> {
    let mut inner = crate::locked(&self.inner);
    let entry = inner.find(id)?;
    let (from, to, text) = entry.log.read(from, max);

    Some(LogRead {
      from,
      to,
      text,
      dropped_before: entry.log.start(),
    })
  }

  /// Every job, newest first.
  pub(crate) fn views(&self) -> Vec<JobView> {
    crate::locked(&self.inner).jobs.iter().rev().map(Entry::view).collect()
  }

  /// Job `id`.
  pub(crate) fn view(&self, id: &str) -> Option<JobView> {
    crate::locked(&self.inner).find(id).map(|entry| entry.view())
  }

  /// What a control of job `id` needs.
  pub(crate) fn handle(&self, id: &str) -> Option<Handle> {
    let mut inner = crate::locked(&self.inner);
    let entry = inner.find(id)?;

    Some(Handle {
      id: entry.view.id.clone(),
      state: entry.view.state,
      pid: entry.view.pid,
      run: entry.view.run,
      paused_by: entry.paused_by,
      cancel_asked: entry.cancel_asked,
      kill: entry.kill.clone(),
    })
  }

  /// The run job `id` trains, once known; `None` too when the job is gone.
  pub(crate) fn run_of(&self, id: &str) -> Option<Key> {
    crate::locked(&self.inner).find(id).and_then(|entry| entry.view.run)
  }

  /// Job `id` trains `run`, learnt once its process took the run.
  pub(crate) fn trains(&self, id: &str, run: Key) {
    if let Some(entry) = crate::locked(&self.inner).find(id) {
      entry.view.run = Some(run);
      entry.carry = Vec::new();
    }
  }

  /// Job `id` was paused by `by`, or resumed with `None`, if it still runs.
  pub(crate) fn paused(&self, id: &str, by: Option<PausedBy>) {
    if let Some(entry) = crate::locked(&self.inner).find(id) {
      entry.controlled = Some(Instant::now());

      match by {
        Some(by) => entry.pause(by),
        None => entry.unpause(),
      }
    }
  }

  /// Job `id`'s run was in `state` when read at `seen`: a running job whose trainer parked shows paused, and one
  /// paused through its run shows running once the trainer works again, whoever asked. A job paused by a signal is
  /// left as it is (its trainer cannot write while stopped), and so is one controlled since `seen`, which the read is
  /// older than. Whether the job changed.
  pub(crate) fn follow(&self, id: &str, state: State, seen: Instant) -> bool {
    let mut inner = crate::locked(&self.inner);
    let Some(entry) = inner.find(id) else {
      return false;
    };

    if entry.controlled.is_some_and(|controlled| seen < controlled) {
      return false;
    }

    match (entry.view.state, entry.paused_by, state) {
      (JobState::Running, None, State::Paused) => {
        entry.pause(PausedBy::Run);
        true
      }
      (JobState::Paused, Some(PausedBy::Run), State::Running | State::Preparing | State::Finishing) => {
        entry.unpause();
        true
      }
      _ => false,
    }
  }

  /// Marks a cancel of job `id` asked; a queued job ends `cancelled` at once. Whether it was queued.
  pub(crate) fn cancel_asked(&self, id: &str) -> bool {
    let mut inner = crate::locked(&self.inner);
    let Some(entry) = inner.find(id) else {
      return false;
    };
    entry.cancel_asked = true;

    if entry.view.state != JobState::Queued {
      return false;
    }

    entry.view.state = JobState::Cancelled;
    entry.view.ended_unix_ms = Some(the_store::now_unix_ms());
    inner.prune();

    true
  }

  /// Closes the list for the server's stop, under one lock: no job is admitted from now on, the queued ones are
  /// cancelled, and every running one is marked cancelled and handed back to be stopped.
  pub(crate) fn close(&self) -> Vec<Handle> {
    let mut inner = crate::locked(&self.inner);
    let now = the_store::now_unix_ms();
    inner.closed = true;

    let mut running = Vec::new();

    for entry in &mut inner.jobs {
      match entry.view.state {
        JobState::Queued => {
          entry.cancel_asked = true;
          entry.view.state = JobState::Cancelled;
          entry.view.ended_unix_ms = Some(now);
        }
        state if state.active() => {
          entry.cancel_asked = true;

          // Admitted but not started yet: nothing to signal, so it is killed before it can start, or as it does.
          if entry.view.pid.is_none() {
            entry.kill.cancel();
          }

          running.push(Handle {
            id: entry.view.id.clone(),
            state,
            pid: entry.view.pid,
            run: entry.view.run,
            paused_by: entry.paused_by,
            cancel_asked: true,
            kill: entry.kill.clone(),
          });
        }
        _ => {}
      }
    }

    running
  }

  /// The job that holds run `run`: one that trains it and is queued, running or paused.
  pub(crate) fn holder(&self, run: &Key) -> Option<JobView> {
    let inner = crate::locked(&self.inner);

    inner
      .jobs
      .iter()
      .find(|entry| entry.view.run.as_ref() == Some(run) && !entry.view.state.finished())
      .map(Entry::view)
  }

  /// How many jobs still run, paused or not.
  pub(crate) fn active(&self) -> usize {
    let inner = crate::locked(&self.inner);

    inner.count(true, JobState::active) + inner.count(false, JobState::active)
  }
}

#[cfg(test)]
mod tests;
