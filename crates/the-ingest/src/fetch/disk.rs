//! Every file call of a download, each made off the async runtime: on the store's leaf lane (one call, or one
//! buffer's write and hash, per task) or, for the placing of a finished file, on its call lane.
//!
//! Each function panics in a debug build when it is called on a thread of the async runtime, which must never block.

use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write as _};
use std::path::{Path, PathBuf};

use the_adapter::IngestError;
use the_store::io::{HASH, on_runtime};
use the_store::{Key, Store};
use tracing::debug;

use super::hashes::Hashes;
use super::lock::{Hold, PartLock, Taken, Writes};
use super::partial::partial_path;
use super::state::{discard, forget, hash_partial, reclaim, save};
use super::stream::Piece;
use super::{TARGET, fetch_error};

// Large enough that the flushes cost little beside the bytes, small enough that a download killed outright loses
// little: the next fetch cuts the partial file back to the last checkpoint and asks for the rest.
/// Bytes a download writes between two flushes of its partial file, each followed by a save of its hashes.
pub(super) const CHECKPOINT_BYTES: u64 = 64 << 20;

/// Panics in a debug build when called on a thread of the async runtime: `what` is a file call.
fn off_runtime(what: &str) {
  debug_assert!(
    !on_runtime(),
    "{what} is a file call and never runs on the async runtime"
  );
}

/// What the first file calls of a download found.
pub(super) enum Begin {
  /// The file is in place, this many bytes long.
  Present(u64),
  /// Another fetch holds the partial file's lock.
  Busy,
  /// The lock is held, and these are the hashes of the partial file's bytes (none if there is no partial file).
  Ready {
    /// The lock and the call's ticket.
    hold: Hold,
    /// The hashes of what the partial file holds (boxed: a hash state is large beside the other answers).
    hashes: Box<Hashes>,
  },
}

/// Looks for `target`, then takes its partial file's lock and hashes what the partial file holds.
///
/// A file in place is reported and nothing else is done. Otherwise its folder is made, the lock tried once, and once
/// it is held the target is looked for again (the fetch that held the lock may have placed it). A partial file left
/// by a download stopped without its closing save is cut back to its last save ([`reclaim`]); its bytes are hashed,
/// reading only those its saved hashes do not cover, a hashing permit held around each buffer.
///
/// # Errors
///
/// [`IngestError::Io`] if the folder cannot be made, the lock file opened or the partial file read;
/// [`IngestError::Unrecognised`] if the lock file keeps being replaced.
pub(super) fn begin(target: &Path, published: Option<u64>, writes: &Writes) -> Result<Begin, IngestError> {
  off_runtime("fetch::disk::begin");

  if let Ok(meta) = fs::metadata(target) {
    return Ok(Begin::Present(meta.len()));
  }

  if let Some(parent) = target.parent() {
    fs::create_dir_all(parent).map_err(|source| IngestError::io(parent, source))?;
  }

  let lock = match PartLock::try_take(target)? {
    Taken::Busy => return Ok(Begin::Busy),
    Taken::Locked(lock) => Some(lock),
    Taken::Unsupported => None,
  };

  let hold = Hold::new(lock, writes.ticket());

  // The fetch that held the lock may have put the file in place meanwhile.
  if let Ok(meta) = fs::metadata(target) {
    return Ok(Begin::Present(meta.len()));
  }

  let partial = partial_path(target);

  if reclaim(&partial)? {
    debug!(target: TARGET, partial = %partial.display(), "cut a partial file back to its last checkpoint");
  }

  #[cfg(test)]
  if let Some(delay) = super::gauge::begin_delay(&partial) {
    std::thread::sleep(delay);
  }

  let hashes = hash_partial(&partial, published)?;

  Ok(Begin::Ready {
    hold,
    hashes: Box::new(hashes),
  })
}

/// The length of the file at `path`; 0 for one that is not there.
pub(super) fn length(path: &Path) -> u64 {
  off_runtime("fetch::disk::length");

  fs::metadata(path).map_or(0, |meta| meta.len())
}

/// The hashes of the partial file at `path` as it is on disk ([`hash_partial`]).
///
/// # Errors
///
/// As [`hash_partial`].
pub(super) fn rehash(path: &Path, published: Option<u64>) -> Result<Hashes, IngestError> {
  off_runtime("fetch::disk::rehash");

  hash_partial(path, published)
}

/// Removes the partial file at `path` and its saved hashes ([`discard`]).
///
/// # Errors
///
/// As [`discard`].
pub(super) fn drop_partial(path: &Path) -> Result<(), IngestError> {
  off_runtime("fetch::disk::drop_partial");

  discard(path)
}

/// Opens the partial file at `path` for one attempt: appended to, or emptied when the attempt starts from the first
/// byte. A `fresh` file (no bytes kept) first loses any hashes left beside it, which are another download's.
///
/// # Errors
///
/// [`IngestError::Io`] if the file cannot be opened or the old hashes removed.
pub(super) fn open(path: &Path, append: bool, fresh: bool) -> Result<File, IngestError> {
  off_runtime("fetch::disk::open");

  if fresh {
    forget(path)?;
  }

  let file = OpenOptions::new()
    .create(true)
    .write(true)
    .append(append)
    .truncate(!append)
    .open(path)
    .map_err(|source| IngestError::io(path, source))?;

  #[cfg(all(test, unix))]
  if let Ok(meta) = file.metadata() {
    use std::os::unix::fs::MetadataExt as _;

    super::gauge::opened(path, meta.ino());
  }

  Ok(file)
}

/// A partial file being written by one attempt: the open file, the hashes of every byte it holds, the bytes written
/// since its last checkpoint, and how many bytes go between two checkpoints.
pub(super) struct Writing {
  /// The open partial file.
  pub(super) file: File,
  /// The hashes of every byte the file holds.
  pub(super) hashes: Hashes,
  /// Where the file is.
  pub(super) path: PathBuf,
  /// Bytes written since the last flush.
  unsynced: u64,
  /// Bytes between two checkpoints: [`CHECKPOINT_BYTES`], unless a test set a shorter interval for this file.
  pub(super) checkpoint: u64,
  /// The first failure; once set, nothing more is written.
  pub(super) failed: Option<IngestError>,
}

impl Writing {
  /// The file at `path`, open as `file`, whose bytes so far hash to `hashes`.
  pub(super) fn new(file: File, hashes: Hashes, path: PathBuf) -> Self {
    // The checkpoint promises hold for any interval: a test runs them on a few mebibytes, not on 64.
    #[cfg(test)]
    let checkpoint = super::gauge::checkpoint_interval(&path).unwrap_or(CHECKPOINT_BYTES);
    #[cfg(not(test))]
    let checkpoint = CHECKPOINT_BYTES;

    Self {
      file,
      hashes,
      path,
      unsynced: 0,
      checkpoint,
      failed: None,
    }
  }
}

/// Writes `piece`, then hashes it holding a hashing permit; every [`Writing::checkpoint`] bytes, a checkpoint. A failure is
/// kept in `writing` and nothing more is written.
pub(super) fn write(mut writing: Writing, piece: Piece) -> (Writing, Piece) {
  off_runtime("fetch::disk::write");

  #[cfg(test)]
  super::gauge::rise(&writing.path, super::gauge::Kind::Writers);

  #[cfg(test)]
  if let Some(delay) = super::gauge::write_delay(&writing.path) {
    std::thread::sleep(delay);
  }

  if writing.failed.is_none() {
    match writing.file.write_all(&piece) {
      Ok(()) => {
        let permit = HASH.acquire_blocking();
        writing.hashes.update(&piece);
        drop(permit);

        writing.unsynced += piece.len() as u64;

        if writing.unsynced >= writing.checkpoint {
          match checkpoint(&writing) {
            Ok(()) => writing.unsynced = 0,
            Err(error) => writing.failed = Some(error),
          }
        }
      }
      Err(source) => writing.failed = Some(IngestError::io(&writing.path, source)),
    }
  }

  #[cfg(test)]
  super::gauge::fall(&writing.path, super::gauge::Kind::Writers);

  (writing, piece)
}

/// The closing checkpoint, once the last piece of an attempt is written; none after a failed write.
///
/// A partial file whose folder is gone (a caller removed it after a cancel) saves nothing, and that is no failure.
pub(super) fn close(mut writing: Writing) -> Writing {
  off_runtime("fetch::disk::close");

  if writing.failed.is_some() {
    return writing;
  }

  match checkpoint(&writing) {
    Ok(()) => writing.unsynced = 0,
    Err(IngestError::Io { source, .. }) if source.kind() == ErrorKind::NotFound => {
      debug!(target: TARGET, partial = %writing.path.display(), "the partial file's folder is gone; nothing saved");
    }
    Err(error) => writing.failed = Some(error),
  }

  writing
}

// The order matters: the hashes are saved only for bytes already flushed, so after a power cut the saved state
// never covers bytes the disk lost. The state carries the file's stamp after the flush; the next write changes it,
// and a resume then trusts only the length the stamp records.
/// Flushes the partial file's bytes to disk, then saves the hashes of its whole blocks beside it, with its stamp.
///
/// # Errors
///
/// [`IngestError::Io`] if the flush, the file's metadata or the save fails.
fn checkpoint(writing: &Writing) -> Result<(), IngestError> {
  let io = |source| IngestError::io(&writing.path, source);

  writing.file.sync_data().map_err(io)?;

  let meta = writing.file.metadata().map_err(io)?;

  save(&writing.path, &writing.hashes, &meta)
}

/// Puts the complete, checked `partial` file in place at `target` and records its fingerprint `blake3` in `store`.
///
/// # Errors
///
/// [`IngestError::Fetch`] naming `url` if the partial file does not hold exactly the `received` bytes (it is
/// removed), [`IngestError::Io`] on a filesystem error, [`IngestError::Store`] if the fingerprint cannot be recorded.
pub(super) fn place(
  store: Option<&Store>,
  url: &str,
  target: &Path,
  partial: &Path,
  received: u64,
  blake3: Key,
) -> Result<(), IngestError> {
  off_runtime("fetch::disk::place");

  // The checksums vouch for the bytes received; the fingerprint is recorded only if the file holds exactly those.
  // Defensive, unreachable unless something else writes to the `.part` file meanwhile.
  let meta = fs::metadata(partial).map_err(|source| IngestError::io(partial, source))?;

  if meta.len() != received {
    let _ = discard(partial);

    return Err(fetch_error(
      url,
      &format!("{} bytes on disk after receiving {received}", meta.len()),
    ));
  }

  // The saved hashes go first, so none is ever left beside a finished file.
  forget(partial)?;
  fs::rename(partial, target).map_err(|source| IngestError::io(target, source))?;

  if let Some(parent) = target.parent() {
    sync_dir(parent);
  }

  let meta = fs::metadata(target).map_err(|source| IngestError::io(target, source))?;

  if let Some(store) = store {
    store.remember_fingerprint(target, &meta, blake3)?;

    #[cfg(test)]
    super::gauge::recorded(target);
  }

  Ok(())
}

// A rename is durable once its folder is flushed; until then a power cut can undo it. The file is whole and checked
// either way and the next fetch would only find its partial file again, so a folder that cannot be flushed (or
// opened: not every platform opens folders) is not a failure.
/// Flushes folder `dir` to disk, so a rename into it survives a power cut.
fn sync_dir(dir: &Path) {
  if let Err(error) = File::open(dir).and_then(|folder| folder.sync_all()) {
    debug!(target: TARGET, dir = %dir.display(), %error, "the folder of a downloaded file was not flushed");
  }
}
