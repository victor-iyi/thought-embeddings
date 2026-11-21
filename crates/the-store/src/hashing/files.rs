//! Hashing files that already exist: store files through a memory map, files the store does not own through buffered
//! reads, and a tier's files as they are copied out of it.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use super::hash_into;
use crate::cancel::Cancel;
use crate::error::{StoreError, io as io_error};
use crate::io::Permits;
use crate::key::Key;
use crate::manifest::FileEntry;

// The size is the number of bytes hashed, not a separate `stat`, so size and hash always describe the same bytes.
/// Hashes one store file, memory-mapped, on every core; returns the number of bytes hashed and their BLAKE3.
///
/// `path` must be a file inside the store or in a producer's own staging: immutable once written. Never pass a file
/// another program may rewrite.
///
/// # Errors
///
/// [`StoreError::Io`] if the file cannot be opened, mapped or read.
fn hash_file(path: &Path) -> Result<(u64, Key), StoreError> {
  tracing::trace!(target: crate::READS, path = %path.display(), "hashing a stored file");

  let mut hasher = blake3::Hasher::new();
  hasher.update_mmap_rayon(path).map_err(io_error(path))?;

  Ok((hasher.count(), hasher.finalize().into()))
}

// What a hash of a source holds is two of these, whatever the file's size, and every file hashed at the same time
// holds its own two. A step this small stays in the processor's cache between the read and the hash; steps of 4 and
// 8 MiB were measured slower as well as larger, and steps under 1 MiB slower on one file at a time.
/// Bytes read per step when hashing a file the store does not own (1 MiB): a power of two, so every step hashes in
/// parallel. Two buffers of this size take turns, so a read holds 2 MiB at most.
pub(crate) const SOURCE_STEP: usize = 1 << 20;

/// The smallest read buffer (64 KiB): what a short file gets, and the step a file that grew is still read in.
const SOURCE_STEP_MIN: usize = 64 << 10;

/// Reads into `buffer` until it is full or the file ends, however little one `read` returns; a short count means
/// the end of the file.
///
/// # Errors
///
/// The error of a failed read, other than an interruption, which is retried.
fn fill(file: &mut impl Read, buffer: &mut [u8]) -> io::Result<usize> {
  let mut filled = 0;

  while filled < buffer.len() {
    match file.read(&mut buffer[filled..]) {
      Ok(0) => break,
      Ok(read) => filled += read,
      Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
      Err(error) => return Err(error),
    }
  }

  Ok(filled)
}

// A source file belongs to someone else (a sync client may rewrite or truncate it at any moment), so it is read, not
// mapped: a truncation then ends the read early instead of raising SIGBUS, and the caller's change check reports it.
// Every step is filled whole before it is hashed, however little one `read` returns, and it is hashed on every core
// while the next step is read into the other buffer.
/// Hashes an open file the store does not own from its current position to its end, with buffered reads.
///
/// Returns the number of bytes read and hashed.
///
/// # Arguments
///
/// * `file` - the open file, positioned at byte `from`.
/// * `path` - its path, for errors.
/// * `from` - the offset `file` is at: `hasher` already holds the bytes before it. It sets where steps fall, so each
///   one after the first starts on a step boundary of the file.
/// * `expected` - the file's size as last seen. It sizes the buffers (a short file gets short ones); a file that
///   grew or shrank is still read to its real end.
/// * `hasher` - the state to extend.
///
/// # Errors
///
/// [`StoreError::Io`] if a read fails (other than by interruption, which is retried).
pub(crate) fn hash_rest(
  file: &mut (impl Read + Send),
  path: &Path,
  from: u64,
  expected: u64,
  hasher: &mut blake3::Hasher,
) -> Result<u64, StoreError> {
  let remaining = usize::try_from(expected.saturating_sub(from)).unwrap_or(usize::MAX);
  // One byte more than what is expected: a file of the expected size then ends in a short read, and the second
  // buffer is never made.
  let size = remaining.saturating_add(1).clamp(SOURCE_STEP_MIN, SOURCE_STEP);
  let into_step = usize::try_from(from % SOURCE_STEP as u64).unwrap_or(0);

  let mut want = (SOURCE_STEP - into_step).min(size);
  let mut filling = vec![0_u8; size];
  let mut hashing = Vec::new();
  let mut filled = fill(file, &mut filling[..want]).map_err(io_error(path))?;
  let mut total = 0_u64;

  loop {
    total += filled as u64;

    if filled < want {
      hash_into(hasher, &filling[..filled]);

      return Ok(total);
    }

    std::mem::swap(&mut filling, &mut hashing);

    if filling.is_empty() {
      filling = vec![0_u8; size];
    }

    let ((), read) = rayon::join(|| hash_into(hasher, &hashing[..filled]), || fill(file, &mut filling));

    filled = read.map_err(io_error(path))?;
    want = size;
  }
}

/// Hashes a whole file the store does not own; returns the number of bytes read and their BLAKE3.
///
/// `expected` is the file's size as last seen; it only sizes the buffers (see [`hash_rest`]). The caller compares
/// the file's metadata before and after the call to detect a change in the middle of the read.
///
/// # Errors
///
/// [`StoreError::Io`] if the file cannot be opened or a read fails.
pub(crate) fn hash_source(path: &Path, expected: u64) -> Result<(u64, Key), StoreError> {
  let mut file = File::open(path).map_err(io_error(path))?;
  let mut hasher = blake3::Hasher::new();
  let bytes = hash_rest(&mut file, path, 0, expected, &mut hasher)?;

  Ok((bytes, hasher.finalize().into()))
}

// A fetch runs one of these per file on every leaf thread at once, so each holds one buffer of at most a step. The
// hasher is fed with plain `update`: a parallel hash would wait on the pool while it holds a permit, and a waiting
// thread could take up another copy that then waits for the permit, which never comes back at a count of one.
/// Copies the file `source` (the tier's) to the new file `target`, hashing each buffer as it goes, and checks the
/// bytes and their BLAKE3 against `entry`; `false` when it stopped early because another copy set `stop`.
///
/// Each buffer is read, written, then hashed under one permit of `permits`, dropped before the next read. A file
/// that turns out longer than `entry` says is stopped as soon as it is.
///
/// # Arguments
///
/// * `key` - the artifact the file belongs to, for errors.
/// * `stop` - shared by the copies of one fetch: a copy that fails sets it, and the others stop before their next
///   buffer.
///
/// # Errors
///
/// [`StoreError::Corrupt`] naming `entry` when the bytes or their hash differ from it, [`StoreError::Cancelled`] once
/// `cancel` is set, and [`StoreError::Io`] if `source` cannot be read or `target` written. Every error sets `stop`.
pub(crate) fn copy_hashed(
  source: &Path,
  target: &Path,
  entry: &FileEntry,
  key: &Key,
  permits: &Permits,
  cancel: &Cancel,
  stop: &AtomicBool,
) -> Result<bool, StoreError> {
  let copied = copy_hashed_inner(source, target, entry, key, permits, cancel, stop);

  if copied.is_err() {
    stop.store(true, Ordering::Relaxed);
  }

  copied
}

/// [`copy_hashed`] without setting `stop` on an error.
///
/// # Errors
///
/// As [`copy_hashed`].
fn copy_hashed_inner(
  source: &Path,
  target: &Path,
  entry: &FileEntry,
  key: &Key,
  permits: &Permits,
  cancel: &Cancel,
  stop: &AtomicBool,
) -> Result<bool, StoreError> {
  let halted = || -> Result<bool, StoreError> {
    cancel.check()?;

    Ok(stop.load(Ordering::Relaxed))
  };

  if halted()? {
    return Ok(false);
  }

  tracing::trace!(target: crate::READS, path = %source.display(), "hashing a tier file as it is copied");

  let mut from = File::open(source).map_err(io_error(source))?;
  let mut to = File::create(target).map_err(io_error(target))?;

  let size = usize::try_from(entry.bytes)
    .unwrap_or(usize::MAX)
    .saturating_add(1)
    .clamp(SOURCE_STEP_MIN, SOURCE_STEP);

  let mut buffer = vec![0_u8; size];
  let mut hasher = blake3::Hasher::new();
  let mut total = 0_u64;

  let corrupt = || StoreError::Corrupt {
    key: *key,
    path: entry.path.clone(),
  };

  loop {
    // Another copy failed: this one's outcome no longer matters, only that it ends.
    if halted()? {
      return Ok(false);
    }

    let read = fill(&mut from, &mut buffer).map_err(io_error(source))?;

    if read == 0 {
      break;
    }

    total += read as u64;

    if total > entry.bytes {
      return Err(corrupt());
    }

    to.write_all(&buffer[..read]).map_err(io_error(target))?;

    let permit = permits.acquire_blocking();
    hasher.update(&buffer[..read]);
    drop(permit);

    if read < buffer.len() {
      break;
    }
  }

  if total != entry.bytes || Key::from(hasher.finalize()) != entry.blake3 {
    return Err(corrupt());
  }

  Ok(true)
}

/// Hashes every listed file under `dir` (an artifact or staging directory), files in parallel.
///
/// `paths` are relative to `dir`. The entries come back in the order of `paths`.
///
/// # Errors
///
/// [`StoreError::Io`] for the first file that cannot be hashed.
pub(crate) fn hash_files(dir: &Path, paths: &[String]) -> Result<Vec<FileEntry>, StoreError> {
  paths
    .par_iter()
    .map(|relative| {
      let (bytes, blake3) = hash_file(&dir.join(relative))?;

      Ok(FileEntry {
        path: relative.clone(),
        bytes,
        blake3,
      })
    })
    .collect()
}

#[cfg(test)]
mod tests;
