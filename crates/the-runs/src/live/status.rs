//! The heartbeat (`status.json`), the states of a run, and how a reader tells a live run from a stale one.

use std::fs::{File, TryLockError};
use std::path::Path;

use serde::{Deserialize, Serialize};
use the_store::{Key, Store};

use super::{Holder, LOCK, folder, holder, read_json};
use crate::error::RunsError;

/// The heartbeat file's name.
pub(crate) const STATUS: &str = "status.json";

/// The state of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
  /// Planned, not started.
  Pending,
  /// Claimed on the tier by a worker.
  Claimed,
  /// Its inputs are being prepared.
  Preparing,
  /// Training.
  Running,
  /// Parked by a request: the process and its device memory stay.
  Paused,
  /// Left after a stop; resumable.
  Stopped,
  /// Writing its record.
  Finishing,
  /// Its record exists.
  Finished,
  /// It ended on an error.
  Failed,
  /// Its lock is free and it neither stopped nor finished: it crashed, and resumes from its last segment.
  Stale,
  /// Started under another numerics epoch.
  Foreign,
}

impl State {
  /// Every state, in declaration order.
  pub const ALL: [Self; 11] = [
    Self::Pending,
    Self::Claimed,
    Self::Preparing,
    Self::Running,
    Self::Paused,
    Self::Stopped,
    Self::Finishing,
    Self::Finished,
    Self::Failed,
    Self::Stale,
    Self::Foreign,
  ];

  /// The state's name, as the status file writes it.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Pending => "pending",
      Self::Claimed => "claimed",
      Self::Preparing => "preparing",
      Self::Running => "running",
      Self::Paused => "paused",
      Self::Stopped => "stopped",
      Self::Finishing => "finishing",
      Self::Finished => "finished",
      Self::Failed => "failed",
      Self::Stale => "stale",
      Self::Foreign => "foreign",
    }
  }
}

/// The heartbeat a trainer rewrites at most once a second.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Status {
  /// The state the trainer is in.
  pub state: State,
  /// Units done.
  pub units: u64,
  /// Units planned, when known.
  pub total: Option<u64>,
  /// Units a second.
  pub rate: Option<f64>,
  /// Seconds left, estimated.
  pub eta_s: Option<f64>,
  /// When this status was written, milliseconds since the Unix epoch.
  pub heartbeat: u64,
  /// The newest segment.
  pub segment: Option<Key>,
  /// The newest state.
  pub state_key: Option<Key>,
  /// The id of the last control request the trainer answered; 0 before any.
  pub control_ack: u64,
  /// The trainer's process id.
  pub pid: u32,
  /// The trainer's machine.
  pub host: String,
  /// The device it trains on.
  pub device: Option<String>,
}

/// What a reader sees of a run's live folder, holding no lock.
#[derive(Clone, Debug, PartialEq)]
pub struct Observed {
  /// Whether a process holds the run's lock.
  pub live: bool,
  /// The run's state: the status's while live; `Stale` when the lock is free and the run neither stopped, finished
  /// nor failed.
  pub state: State,
  /// The last status written, if any.
  pub status: Option<Status>,
  /// Who holds or held the lock, as its file says.
  pub holder: Holder,
}

/// The `status.json` of a live folder; `None` when there is none.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] if it exists and cannot be read.
pub fn read_status(dir: &Path) -> Result<Option<Status>, RunsError> {
  read_json(&dir.join(STATUS))
}

/// What `run`'s live folder in `store` says, with no lock held after the call; `None` when there is no folder.
///
/// A run is live while its lock is held. With the lock free, a run whose status is not `stopped`, `finished` or
/// `failed` is `stale`. The lock is tested by taking it for a moment, which a starting trainer waits out. This is the
/// one place a lock-free run's state is decided; a listing shows the same.
///
/// # Errors
///
/// [`RunsError::Io`] if the lock cannot be tested, and the errors of [`read_status`].
pub fn observe(store: &Store, run: &Key) -> Result<Option<Observed>, RunsError> {
  let dir = folder(store, run)?;
  let path = dir.join(LOCK);

  let lock = match File::open(&path) {
    Ok(lock) => lock,
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
    Err(source) => return Err(RunsError::Io { path, source }),
  };

  let live = match lock.try_lock_shared() {
    Ok(()) => false,
    Err(TryLockError::WouldBlock) => true,
    Err(TryLockError::Error(source)) => return Err(RunsError::Io { path, source }),
  };
  drop(lock);

  let status = read_status(&dir)?;

  let state = match (&status, live) {
    (Some(status), true) => status.state,
    (None, true) => State::Preparing,
    (Some(status), false) if matches!(status.state, State::Stopped | State::Finished | State::Failed) => status.state,
    (_, false) => State::Stale,
  };

  Ok(Some(Observed {
    live,
    state,
    status,
    holder: holder(&path),
  }))
}

#[cfg(test)]
mod tests {
  use super::State;

  #[test]
  fn every_state_is_listed_once_by_the_name_its_status_file_writes() -> Result<(), serde_json::Error> {
    for state in State::ALL {
      assert_eq!(serde_json::to_value(state)?, state.name());
      assert_eq!(State::ALL.iter().filter(|other| **other == state).count(), 1);
    }

    Ok(())
  }
}
