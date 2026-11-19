//! The advisory lock beside a partial download (`<file>.part.lock`), so two fetches of one folder never write one
//! `.part` file at once.

use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Once;

use the_adapter::IngestError;
use tracing::{debug, warn};

use super::PARTIAL;

/// The suffix of the lock file beside a partial download, after [`PARTIAL`] (`S1.mat.part.lock`).
pub(super) const LOCK: &str = ".lock";

/// How often a lock is taken again after the file it was taken on turned out to be unlinked meanwhile.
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

/// An exclusive lock on one partial download, held for as long as the guard lives.
///
/// It owns the open lock file, so a later writer can keep it alive beyond the call that took it. Dropping it removes
/// the lock file and releases the lock.
#[derive(Debug)]
pub(super) struct PartLock {
  /// The open lock file; the lock lives on it.
  file: File,
  /// Where the lock file is, removed once the guard drops.
  path: PathBuf,
}

impl PartLock {
  /// Takes the lock beside `target`'s partial download; `None` where the filesystem has no locks (warned once).
  ///
  /// # Errors
  ///
  /// [`IngestError::Unrecognised`] if another fetch holds the lock, [`IngestError::Io`] if the lock file cannot be
  /// opened.
  pub(super) fn take(target: &Path) -> Result<Option<Self>, IngestError> {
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
        Err(TryLockError::WouldBlock) => {
          return Err(IngestError::Unrecognised {
            path: target.to_owned(),
            reason: "another fetch is downloading it".to_owned(),
          });
        }
        Err(TryLockError::Error(source)) if source.kind() == ErrorKind::Unsupported => {
          UNSUPPORTED.call_once(|| {
            warn!(path = %path.display(), "no file locks here; two fetches of one folder are not kept apart");
          });

          return Ok(None);
        }
        Err(TryLockError::Error(source)) => return Err(IngestError::io(&path, source)),
      }

      // The holder before us removes the file as it lets go: a lock taken on a file no longer linked guards nothing.
      if same_file(&path, &file) {
        debug!(path = %path.display(), "locked");

        return Ok(Some(Self { file, path }));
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
