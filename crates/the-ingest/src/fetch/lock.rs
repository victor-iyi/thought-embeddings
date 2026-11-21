//! The advisory lock beside a partial download (`<file>.part.lock`), so two fetches of one folder never write one
//! `.part` file at once, and the count of a call's downloads still writing, so a blocking call can wait for them.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, Once, PoisonError};
use std::time::Duration;

use the_adapter::IngestError;
use the_store::io::{Lane, on_runtime, try_pool};
use tracing::{debug, warn};

use super::PARTIAL;

/// The suffix of the lock file beside a partial download, after [`PARTIAL`] (`S1.mat.part.lock`).
pub(super) const LOCK: &str = ".lock";

/// The first wait before a held lock is tried again; each later wait doubles it, up to [`LOCK_WAIT_MAX`].
pub(super) const LOCK_WAIT_FIRST: Duration = Duration::from_millis(50);

/// The longest wait between two tries of a held lock.
pub(super) const LOCK_WAIT_MAX: Duration = Duration::from_secs(1);

/// How often a lock is taken again at once after the file it was taken on turned out to be unlinked meanwhile.
const RELINKS: usize = 3;

/// Makes the warning about a filesystem without locks appear once per process, not once per file.
static UNSUPPORTED: Once = Once::new();

/// `<target>.part.lock`: the file whose lock guards `<target>.part`.
pub(super) fn lock_path(target: &Path) -> PathBuf {
  let mut name = target.as_os_str().to_owned();
  name.push(PARTIAL);
  name.push(LOCK);

  PathBuf::from(name)
}

/// What one try at a partial download's lock found.
#[derive(Debug)]
pub(super) enum Taken {
  /// The lock, held until the guard drops.
  Locked(PartLock),
  /// Another fetch holds it.
  Busy,
  /// The filesystem has no locks: the download goes on unlocked (warned once).
  Unsupported,
}

/// An exclusive lock on one partial download, held for as long as the guard lives.
///
/// It owns the open lock file, so a later writer can keep it alive beyond the call that took it. Dropping it removes
/// the lock file and releases the lock, which are file calls: it is dropped off the async runtime ([`Hold`]).
#[derive(Debug)]
pub(super) struct PartLock {
  /// The open lock file; the lock lives on it.
  file: File,
  /// Where the lock file is, removed once the guard drops.
  path: PathBuf,
}

impl PartLock {
  /// Tries once to take the lock beside `target`'s partial download, without waiting.
  ///
  /// # Errors
  ///
  /// [`IngestError::Unrecognised`] if the lock file keeps being replaced under it, [`IngestError::Io`] if the lock
  /// file cannot be opened or locked.
  pub(super) fn try_take(target: &Path) -> Result<Taken, IngestError> {
    let path = lock_path(target);

    for _ in 0..RELINKS {
      let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)
        .map_err(|source| IngestError::io(&path, source))?;

      match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(Taken::Busy),
        Err(TryLockError::Error(source)) if source.kind() == ErrorKind::Unsupported => {
          UNSUPPORTED.call_once(|| {
            warn!(path = %path.display(), "no file locks here; two fetches of one folder are not kept apart");
          });

          return Ok(Taken::Unsupported);
        }
        Err(TryLockError::Error(source)) => return Err(IngestError::io(&path, source)),
      }

      // The holder before us removes the file as it lets go: a lock taken on a file no longer linked guards nothing.
      if same_file(&path, &file) {
        debug!(path = %path.display(), "locked");

        return Ok(Taken::Locked(Self { file, path }));
      }
    }

    Err(IngestError::Unrecognised {
      path: target.to_owned(),
      reason: "its lock file keeps being replaced by another fetch".to_owned(),
    })
  }
}

impl Drop for PartLock {
  /// Removes the lock file first, so the next fetch makes its own, then lets go of the lock.
  fn drop(&mut self) {
    // Best effort: a leftover lock file is harmless and the next fetch locks it as it is.
    let _ = fs::remove_file(&self.path);
    let _ = self.file.unlock();
  }
}

/// Whether `path` still names the open `file`.
#[cfg(unix)]
fn same_file(path: &Path, file: &File) -> bool {
  use std::os::unix::fs::MetadataExt as _;

  match (fs::metadata(path), file.metadata()) {
    (Ok(linked), Ok(open)) => linked.dev() == open.dev() && linked.ino() == open.ino(),
    _ => false,
  }
}

/// Whether `path` still names the open `file`; where inodes cannot be compared the lock is taken as it is.
#[cfg(not(unix))]
fn same_file(_: &Path, _: &File) -> bool {
  true
}

/// The downloads of one call that may still write: a blocking call waits for none to be left before it returns.
///
/// Each download holds a [`Ticket`] beside its lock, and its writer holds both until its last write and its closing
/// save are done, however the download ended.
#[derive(Debug, Clone, Default)]
pub(crate) struct Writes(Arc<(Mutex<usize>, Condvar)>);

impl Writes {
  /// A ticket counted until it drops.
  pub(super) fn ticket(&self) -> Ticket {
    *self.0.0.lock().unwrap_or_else(PoisonError::into_inner) += 1;

    Ticket(self.clone())
  }

  /// Blocks this thread until no ticket is left; at once when none is.
  ///
  /// Only a plain thread calls it (a blocking call already refused the runtime's threads and rayon's), and the wait
  /// is bounded: a download's writer has at most a few buffers left to write and one save.
  pub(crate) fn wait(&self) {
    let (count, idle) = &*self.0;
    let held = count.lock().unwrap_or_else(PoisonError::into_inner);

    drop(
      idle
        .wait_while(held, |left| *left > 0)
        .unwrap_or_else(PoisonError::into_inner),
    );
  }
}

/// One download counted in its call's [`Writes`] until this drops.
#[derive(Debug)]
pub(super) struct Ticket(Writes);

impl Drop for Ticket {
  fn drop(&mut self) {
    let (count, idle) = &*self.0.0;
    let mut left = count.lock().unwrap_or_else(PoisonError::into_inner);

    *left = left.saturating_sub(1);
    idle.notify_all();
  }
}

/// A download's lock (none where the filesystem has no locks) and its call's ticket, given up together.
///
/// The lock goes first and the ticket after it, so a call that waits for its tickets finds every lock free. A hold
/// dropped on a thread of the async runtime gives both up on the store's leaf lane, since releasing a lock is a file
/// call.
#[derive(Debug)]
pub(super) struct Hold {
  /// The lock, if the filesystem has locks.
  lock: Option<PartLock>,
  /// Counts the download in its call.
  ticket: Option<Ticket>,
}

impl Hold {
  /// A hold of `lock` for the call whose ticket is `ticket`.
  pub(super) const fn new(lock: Option<PartLock>, ticket: Ticket) -> Self {
    Self {
      lock,
      ticket: Some(ticket),
    }
  }
}

impl Drop for Hold {
  fn drop(&mut self) {
    let (lock, ticket) = (self.lock.take(), self.ticket.take());

    let release = move || {
      drop(lock);
      drop(ticket);
    };

    if !on_runtime() {
      release();

      return;
    }

    match try_pool(Lane::Leaf) {
      Ok(pool) => pool.spawn(release),
      // No lane to hand it to: released here rather than kept for good.
      Err(_) => release(),
    }
  }
}
