//! The reader thread that follows a live run and feeds its events to a queue.
//!
//! # Examples
//!
//! Shown in use by `tests/runs/test_runs.py::test_following_a_finished_run_reads_it_once_and_ends`.

use std::time::Duration;

use the::runs::RunFollower;
use the::runs::reader::Following;
use the::store::{Cancel, Key, Store};

use super::filter::EventFilter;
use super::queue::Queue;
use super::read::read;
use crate::runs::job::Job;

// The follower returns as soon as something is new, so this only bounds how long one wait lasts.
/// The longest one wait of a follower for new lines.
const WAIT: Duration = Duration::from_secs(60);

/// Follows `run` while it is written, putting each admitted event on `queue` once, in order; stops when the run is no
/// longer written (after its last lines), `cancel` fires, or a read fails, which ends the queue with the error.
///
/// A run this process's `job` trains is followed until the job ends: the follower waits for a run with no log yet, and
/// reads on into the job's attempt of a run that ended before it.
pub(super) fn follow_run(
  store: &Store,
  run: &Key,
  filter: &EventFilter,
  job: Option<&Job>,
  queue: &Queue,
  cancel: &Cancel,
) {
  let taking = || job.is_some_and(|job| !job.has_ended());

  let mut reader = match RunFollower::open_taken(store, run, cancel, taking) {
    Ok(Some(reader)) => reader,
    Ok(None) => return queue.finish(Ok(())),
    Err(error) => return queue.finish(Err(crate::error::with_causes(&error))),
  };

  loop {
    if cancel.is_cancelled() {
      return queue.finish(Ok(()));
    }

    let followed = match reader.wait_taken(WAIT, cancel, taking) {
      Ok(followed) => followed,
      Err(error) => return queue.finish(Err(crate::error::with_causes(&error))),
    };

    let mut batch = Vec::with_capacity(followed.lines.len());

    for line in followed.lines.iter().filter(|line| filter.admits(line)) {
      match read(line) {
        Ok(read) => batch.push(read),
        Err(message) => {
          queue.push(batch, cancel);

          return queue.finish(Err(message));
        }
      }
    }

    if !queue.push(batch, cancel) {
      return queue.finish(Ok(()));
    }

    if followed.following != Following::Live {
      return queue.finish(Ok(()));
    }
  }
}
