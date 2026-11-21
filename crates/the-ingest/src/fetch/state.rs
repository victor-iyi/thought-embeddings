//! The hashes of a partial download, saved beside it as `<file>.part.state`, so a later fetch reads only the bytes
//! that follow the saved state instead of the whole partial file.
//!
//! The rules that keep a state honest:
//!
//! - It is written only after the bytes it covers are flushed to disk, with the partial file's stamp at that moment:
//!   its size, modification and change times, inode and device. A download saves one every so many bytes and once
//!   more when it stops writing.
//! - It is removed before its partial file is removed, cut back or started anew.
//! - A state is used only while the partial file's stamp is the one it was saved with: the file was not written,
//!   grown, cut or replaced since. A state that is missing, torn, of another format, or saved for another stamp is
//!   not used. It is removed before the file is added to.
//! - One case is reclaimed rather than read in full: the same file (device and inode) that only grew past the length
//!   its stamp records, as a process killed in the middle of a stream leaves it. The bytes after that length were
//!   never flushed under a state, so the download cuts them off ([`reclaim`]), reads what is left from its first byte,
//!   and goes on from there.
//!
//! So a state that cannot be used costs a full read of the partial file, never a wrong hash. The bytes a state
//! covers are not read again: their file's stamp vouches for them, as it vouches for a source's fingerprint in the
//! store.

use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use the_adapter::IngestError;
use the_store::io::HASH;

use super::PARTIAL;
use super::hashes::{BLOCK, CHUNK, Hashes, Saved};
use super::lock::LOCK;

/// The suffix of a partial download's saved hashes (`S1.mat.part.state`).
const STATE: &str = ".state";

/// The suffix of a state while it is being written (`S1.mat.part.state.tmp`), before it is renamed into place.
const ASIDE: &str = ".tmp";

/// What a partial file looked like when its hashes were saved; any write, cut or replacement since changes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
struct Stamp {
  /// Size in bytes.
  bytes: u64,
  /// Modification time, nanoseconds since the Unix epoch.
  modified_ns: i64,
  /// Change time, nanoseconds since the Unix epoch (Unix; 0 elsewhere). User code cannot set it, so a rewrite that
  /// restores the modification time still shows.
  changed_ns: i64,
  /// Inode number (Unix; 0 elsewhere).
  inode: u64,
  /// Device number (Unix; 0 elsewhere).
  device: u64,
}

impl Stamp {
  /// The stamp of a file whose metadata is `meta`.
  fn of(meta: &Metadata) -> Self {
    let modified_ns = meta
      .modified()
      .ok()
      .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
      .map_or(0, |since| i64::try_from(since.as_nanos()).unwrap_or(i64::MAX));

    #[cfg(unix)]
    let (changed_ns, inode, device) = {
      use std::os::unix::fs::MetadataExt as _;

      let changed = meta
        .ctime()
        .saturating_mul(1_000_000_000)
        .saturating_add(meta.ctime_nsec());

      (changed, meta.ino(), meta.dev())
    };

    #[cfg(not(unix))]
    let (changed_ns, inode, device) = (0, 0, 0);

    Self {
      bytes: meta.len(),
      modified_ns,
      changed_ns,
      inode,
      device,
    }
  }
}

/// What `<file>.part.state` holds: the saved hashes, and the stamp of the partial file they were saved for.
#[derive(Debug, Serialize, Deserialize)]
struct State {
  /// The hashes of the partial file's whole blocks.
  hashes: Saved,
  /// The partial file as it was when they were saved.
  file: Stamp,
}

/// `<partial>.state`: where the hashes of `partial` are saved.
pub(super) fn state_path(partial: &Path) -> PathBuf {
  let mut name = partial.as_os_str().to_owned();
  name.push(STATE);

  PathBuf::from(name)
}

/// Where a state is written before it is renamed to `state`: `<state>.tmp`.
fn aside_path(state: &Path) -> PathBuf {
  let mut name = state.as_os_str().to_owned();
  name.push(ASIDE);

  PathBuf::from(name)
}

/// Whether `name` is what a download leaves while it runs.
///
/// That is a partial file (`x.part`), the hashes saved beside one (`x.part.state`), or a state a killed fetch left
/// half written (`x.part.state.tmp`), or the lock a fetch took on one (`x.part.lock`).
pub(super) fn is_remains(name: &str) -> bool {
  let state = name.strip_suffix(ASIDE).unwrap_or(name).strip_suffix(STATE);
  let lock = name.strip_suffix(LOCK);

  name.ends_with(PARTIAL)
    || state.is_some_and(|partial| partial.ends_with(PARTIAL))
    || lock.is_some_and(|partial| partial.ends_with(PARTIAL))
}

/// Saves the hashes of the whole blocks of `partial` with `file`, the partial file's metadata.
///
/// Call it only once every byte hashed is flushed to disk, with `file` its metadata after the last write. A later
/// write changes the stamp; a resume then trusts only the length it records. Nothing is written before the first
/// block is closed, so a small file never has a state.
///
/// # Errors
///
/// [`IngestError::Io`] if the state cannot be written, [`IngestError::Json`] if it cannot be serialised.
pub(super) fn save(partial: &Path, hashes: &Hashes, file: &Metadata) -> Result<(), IngestError> {
  let Some(saved) = hashes.saved() else {
    return Ok(());
  };

  let path = state_path(partial);
  let aside = aside_path(&path);

  let state = State {
    hashes: saved,
    file: Stamp::of(file),
  };

  let text = serde_json::to_vec(&state).map_err(|source| IngestError::Json {
    path: path.clone(),
    source,
  })?;

  // Written aside and renamed, so a reader finds the old state or the new one. Not flushed: a state lost or torn by
  // a power cut does not parse, and the partial file is then read in full.
  fs::write(&aside, text).map_err(|source| IngestError::io(&aside, source))?;

  fs::rename(&aside, &path).map_err(|source| IngestError::io(&path, source))
}

/// Removes the file at `path`; one that is not there is not an error.
///
/// # Errors
///
/// [`IngestError::Io`] if the file is there and cannot be removed.
fn remove(path: &Path) -> Result<(), IngestError> {
  match fs::remove_file(path) {
    Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(IngestError::io(path, error)),
    _ => Ok(()),
  }
}

/// Removes the saved hashes of `partial`, if there are any, and a state a killed fetch left half written.
///
/// # Errors
///
/// [`IngestError::Io`] if either is there and cannot be removed.
pub(super) fn forget(partial: &Path) -> Result<(), IngestError> {
  let path = state_path(partial);

  remove(&aside_path(&path))?;

  remove(&path)
}

/// Removes `partial` and its saved hashes, the hashes first.
///
/// # Errors
///
/// [`IngestError::Io`] if either is there and cannot be removed.
pub(super) fn discard(partial: &Path) -> Result<(), IngestError> {
  forget(partial)?;
  remove(partial)
}

/// The saved hashes of `partial`, whose metadata is `meta`, if its state can be used.
///
/// It can if it reads, is of this format, was saved for the file as it is now (same stamp), and covers less than
/// the file holds.
fn load(partial: &Path, meta: &Metadata) -> Option<Hashes> {
  let text = fs::read(state_path(partial)).ok()?;
  let state: State = serde_json::from_slice(&text).ok()?;

  // A file written, cut or replaced since the save may hold other bytes where the state vouches for them.
  if state.file != Stamp::of(meta) {
    return None;
  }

  // A state is saved once a byte followed it: one that covers the whole file, or more, was not saved for this file.
  if state.hashes.bytes >= meta.len() {
    return None;
  }

  Hashes::resume(&state.hashes, BLOCK)
}

/// Cuts `partial` back to the length its saved state's stamp records, when the file only grew since that save.
///
/// That is the same file (device and inode), at least as long as the stamp says, as a download stopped without its
/// closing save leaves it: the bytes past the stamp were written after the last flush the state vouches for. The
/// state itself is no longer used for those bytes: the file's stamp changes with the cut, so [`hash_partial`] then
/// reads what is left from its first byte. Any other file is left as it is. Returns whether it cut.
///
/// # Errors
///
/// [`IngestError::Io`] if the file cannot be cut.
pub(super) fn reclaim(partial: &Path) -> Result<bool, IngestError> {
  let Ok(meta) = fs::metadata(partial) else {
    return Ok(false);
  };

  let Some(state) = fs::read(state_path(partial))
    .ok()
    .and_then(|text| serde_json::from_slice::<State>(&text).ok())
  else {
    return Ok(false);
  };

  let now = Stamp::of(&meta);

  // Equal stamps are used as they are; another file, or a shorter one, is not the one the state was saved for. Where
  // the platform gives no inode (0), no file can be told to be the same one.
  if state.file == now
    || now.inode == 0
    || (state.file.device, state.file.inode) != (now.device, now.inode)
    || now.bytes < state.file.bytes
  {
    return Ok(false);
  }

  let io = |source| IngestError::io(partial, source);

  OpenOptions::new()
    .write(true)
    .open(partial)
    .and_then(|file| file.set_len(state.file.bytes))
    .map_err(io)?;

  Ok(true)
}

/// The hashes of a partial download as it is on disk, reading only the bytes that follow its saved state.
///
/// A `partial` file that is not there hashes to nothing: nothing was downloaded yet. One longer than the `published`
/// size cannot be a prefix of the file: it is removed, with its state, and the download starts over. A state that
/// cannot be used (also one saved before the file last changed) is removed, and the file read from its first byte.
///
/// # Errors
///
/// [`IngestError::Io`] if the file cannot be read or removed.
pub(super) fn hash_partial(partial: &Path, published: Option<u64>) -> Result<Hashes, IngestError> {
  let Ok(meta) = fs::metadata(partial) else {
    return Ok(Hashes::new());
  };

  if published.is_some_and(|bytes| meta.len() > bytes) {
    discard(partial)?;
    return Ok(Hashes::new());
  }

  let io = |source| IngestError::io(partial, source);
  let mut reader = File::open(partial).map_err(io)?;
  let mut buffer = vec![0_u8; CHUNK];

  if let Some(mut hashes) = load(partial, &meta) {
    let covered = hashes.bytes;

    reader.seek(SeekFrom::Start(covered)).map_err(io)?;
    read_rest(&mut reader, &mut hashes, &mut buffer).map_err(io)?;

    if hashes.bytes > covered {
      return Ok(hashes);
    }

    // The file changed while it was read: the state no longer speaks for it.
    reader.seek(SeekFrom::Start(0)).map_err(io)?;
  }

  // No state speaks for this file. One left beside it goes now, so the download that adds to the file never leaves
  // it standing beside the hashes of other bytes.
  forget(partial)?;

  let mut hashes = Hashes::new();
  read_rest(&mut reader, &mut hashes, &mut buffer).map_err(io)?;

  Ok(hashes)
}

/// Feeds `hashes` everything `reader` still holds, a buffer at a time.
///
/// # Errors
///
/// The reader's error.
fn read_rest(reader: &mut File, hashes: &mut Hashes, buffer: &mut [u8]) -> std::io::Result<()> {
  loop {
    let mut filled = 0;

    // A full buffer per step, so a whole block is hashed in one piece.
    while filled < buffer.len() {
      match reader.read(&mut buffer[filled..]) {
        Ok(0) => break,
        Ok(read) => filled += read,
        Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
        Err(error) => return Err(error),
      }
    }

    // The permit is held around the hashing only, never around a read.
    let permit = HASH.acquire_blocking();
    hashes.update(&buffer[..filled]);
    drop(permit);

    if filled < buffer.len() {
      return Ok(());
    }
  }
}
