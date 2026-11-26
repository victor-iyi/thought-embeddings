//! The live area: one machine-local folder per run under the store's `local/live`, held by an OS file lock while
//! a trainer lives.
//!
//! ```text
//! <store root>/local/live/<run key>/
//!   lock                 the OS lock; holds who took it
//!   open.json            written once per attempt: the `open` event's content
//!   status.json          the heartbeat, rewritten whole (temporary file, then rename)
//!   control.json         a request with a rising id, written by a client
//!   control.lock         held by a client from sending a request until it is answered
//!   events-000012.jsonl  the open stretch: events since segment 11
//!   system-000012.jsonl  device samples since segment 11
//! ```

mod host;
mod status;

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use the_store::{Key, Store};

pub use host::host_name;
// The one wall clock, under the names this crate's modules already reach it by.
pub use status::{Observed, State, Status, observe, read_status};
pub(crate) use the_store::{now_unix_ms, now_unix_s};

use crate::error::{RunsError, io, json};
use crate::event::Open;

/// The store's local area that holds every live folder.
pub const AREA: the_store::Area = the_store::Area::Live;

/// The lock file's name inside a live folder.
pub(crate) const LOCK: &str = "lock";

/// The `open.json` file's name.
pub(crate) const OPEN: &str = "open.json";

// A reader that tests the lock holds it for a moment; a start that meets it then waits this long before it answers
// `Busy`.
/// How many times an open tries the lock before it answers `Busy`.
const LOCK_TRIES: u32 = 5;

/// The pause between two tries.
const LOCK_PAUSE: Duration = Duration::from_millis(10);

/// The live folder of `run` in `store`; it may not exist.
///
/// # Errors
///
/// The store's error when its local area cannot be made.
pub fn folder(store: &Store, run: &Key) -> Result<PathBuf, RunsError> {
  Ok(store.local(AREA)?.join(run.to_hex()))
}

/// Who holds a live run, as its lock file says.
#[derive(Clone, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Holder {
  /// The holder's process id.
  pub pid: Option<u32>,
  /// The holder's machine.
  pub host: Option<String>,
  /// When it took the lock, milliseconds since the Unix epoch.
  pub since_unix_ms: Option<u64>,
}

/// What [`Live::open`] found.
#[derive(Debug)]
pub enum Opened {
  /// The lock is ours for as long as the value lives.
  Mine(Live),
  /// Another process holds it.
  Busy(Holder),
}

/// A run's live folder with its lock held: the proof a caller is the run's one trainer on this machine.
#[derive(Debug)]
pub struct Live {
  /// The run's key.
  run: Key,
  /// The folder.
  dir: PathBuf,
  /// The locked file; the lock goes with it.
  lock: File,
}

impl Live {
  /// Takes `run`'s lock in `store`'s live area, making the folder if needed.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] if the folder or the lock file cannot be made or locked for a reason other than another
  /// holder.
  pub fn open(store: &Store, run: &Key) -> Result<Opened, RunsError> {
    let dir = folder(store, run)?;
    let path = dir.join(LOCK);
    let mut tries = 0;

    // A lock taken on a file that a removal unlinked meanwhile guards nothing: the folder is made again and the lock
    // taken on the file its path names now.
    let mut lock = loop {
      fs::create_dir_all(&dir).map_err(io(&dir))?;

      let opened = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path);

      let lock = match opened {
        Ok(lock) => lock,
        // A finished run removed the folder between the two calls: it is made again, as one of the tries.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && tries + 1 < LOCK_TRIES => {
          tries += 1;

          continue;
        }
        Err(source) => return Err(RunsError::Io { path, source }),
      };

      let taken = match lock.try_lock() {
        Ok(()) => names(&path, &lock)?,
        Err(TryLockError::WouldBlock) => false,
        Err(TryLockError::Error(source)) => return Err(RunsError::Io { path, source }),
      };

      if taken {
        break lock;
      }

      if tries + 1 >= LOCK_TRIES {
        return Ok(Opened::Busy(holder(&path)));
      }

      tries += 1;
      std::thread::sleep(LOCK_PAUSE);
    };

    let holder = Holder {
      pid: Some(std::process::id()),
      host: Some(host_name().to_owned()),
      since_unix_ms: Some(now_unix_ms()),
    };
    let bytes = serde_json::to_vec(&holder).map_err(json(&path))?;

    lock.set_len(0).map_err(io(&path))?;
    lock.write_all(&bytes).map_err(io(&path))?;

    Ok(Opened::Mine(Live { run: *run, dir, lock }))
  }

  /// The run's key.
  #[must_use]
  pub fn run(&self) -> &Key {
    &self.run
  }

  /// The live folder.
  #[must_use]
  pub fn dir(&self) -> &Path {
    &self.dir
  }

  /// Writes `open.json`, the `open` event's content of this attempt, whole.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] or [`RunsError::Json`] if it cannot be written.
  pub fn write_open(&self, open: &Open) -> Result<(), RunsError> {
    let path = self.dir.join(OPEN);
    let bytes = serde_json::to_vec_pretty(open).map_err(json(&path))?;

    Ok(the_store::write_replacing(&path, &bytes, false)?)
  }

  /// Writes `status.json` whole: a reader sees the old status or the new one, never a mix.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] or [`RunsError::Json`] if it cannot be written.
  pub fn write_status(&self, status: &Status) -> Result<(), RunsError> {
    let path = self.dir.join(status::STATUS);
    let bytes = serde_json::to_vec(status).map_err(json(&path))?;

    the_store::write_replacing(&path, &bytes, false)?;
    crate::reader::wake::notify(&self.run, crate::reader::wake::Signal::Status);

    Ok(())
  }

  /// Removes the live folder and releases the lock: what a finished run leaves.
  ///
  /// # Errors
  ///
  /// [`RunsError::Io`] if the folder cannot be removed.
  pub fn remove(self) -> Result<(), RunsError> {
    fs::remove_dir_all(&self.dir).map_err(io(&self.dir))?;
    drop(self.lock);

    Ok(())
  }
}

/// Whether `path` still names the file `lock` has open; `false` when nothing is there.
///
/// # Errors
///
/// [`RunsError::Io`] if either cannot be asked about.
#[cfg(unix)]
fn names(path: &Path, lock: &File) -> Result<bool, RunsError> {
  use std::os::unix::fs::MetadataExt;

  let held = lock.metadata().map_err(io(path))?;

  match fs::metadata(path) {
    Ok(named) => Ok(named.dev() == held.dev() && named.ino() == held.ino()),
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
    Err(source) => Err(RunsError::Io {
      path: path.to_path_buf(),
      source,
    }),
  }
}

// Elsewhere an open file cannot be unlinked, so the path always names the file the lock was taken on.
/// Whether `path` still names the file `lock` has open: always, where an open file cannot be removed.
#[cfg(not(unix))]
#[expect(clippy::unnecessary_wraps, reason = "the Unix form can fail")]
fn names(_path: &Path, _lock: &File) -> Result<bool, RunsError> {
  Ok(true)
}

/// The `open.json` of a live folder; `None` when there is none.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] if it exists and cannot be read.
pub fn read_open(dir: &Path) -> Result<Option<Open>, RunsError> {
  read_json(&dir.join(OPEN))
}

/// Whoever the lock file at `path` names; an empty holder when it names no one readable.
fn holder(path: &Path) -> Holder {
  fs::read(path)
    .ok()
    .and_then(|bytes| serde_json::from_slice(&bytes).ok())
    .unwrap_or_default()
}

/// Reads a JSON file; `None` when it does not exist.
///
/// # Errors
///
/// [`RunsError::Io`] or [`RunsError::Json`] if it exists and cannot be read.
pub(crate) fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<Option<T>, RunsError> {
  match fs::read(path) {
    Ok(bytes) => serde_json::from_slice(&bytes).map(Some).map_err(json(path)),
    Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
    Err(source) => Err(RunsError::Io {
      path: path.to_path_buf(),
      source,
    }),
  }
}
