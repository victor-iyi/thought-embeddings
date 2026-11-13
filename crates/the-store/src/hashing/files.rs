//! Hashing files that already exist: store files through a memory map, files the store does not own through buffered
//! reads.

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use rayon::prelude::*;

use super::hash_into;
use crate::error::{StoreError, io as io_error};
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
mod tests {
  use std::fs;
  use std::io::{Seek, SeekFrom};

  use super::*;
  use crate::testing::{TestResult, bytes};

  #[test]
  fn hashing_a_source_and_mapping_a_store_file_agree_across_step_boundaries() -> TestResult {
    let dir = tempfile::tempdir()?;

    for len in [
      0,
      1,
      SOURCE_STEP_MIN - 1,
      SOURCE_STEP_MIN,
      SOURCE_STEP - 1,
      SOURCE_STEP,
      SOURCE_STEP + 1,
      2 * SOURCE_STEP + 7,
      // Many steps: both buffers take several turns each.
      9 * SOURCE_STEP + SOURCE_STEP_MIN + 3,
    ] {
      let bytes = bytes(len);
      let path = dir.path().join("f.bin");
      fs::write(&path, &bytes)?;

      let expected = (len as u64, Key::from(blake3::hash(&bytes)));
      assert_eq!(hash_source(&path, len as u64)?, expected, "source, {len} bytes");
      assert_eq!(hash_file(&path)?, expected, "mapped, {len} bytes");
    }

    assert!(matches!(
      hash_source(&dir.path().join("absent"), 0),
      Err(StoreError::Io { .. })
    ));

    assert!(matches!(
      hash_file(&dir.path().join("absent")),
      Err(StoreError::Io { .. })
    ));

    Ok(())
  }

  /// A reader that hands out at most seven bytes per call and is interrupted before every third one.
  struct Trickle<'a> {
    left: &'a [u8],
    calls: usize,
  }

  impl Read for Trickle<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
      self.calls += 1;

      if self.calls.is_multiple_of(3) {
        return Err(io::ErrorKind::Interrupted.into());
      }

      let take = self.left.len().min(buf.len()).min(7);
      buf[..take].copy_from_slice(&self.left[..take]);
      self.left = &self.left[take..];

      Ok(take)
    }
  }

  #[test]
  fn a_step_is_filled_whole_however_little_one_read_returns() -> TestResult {
    let bytes = bytes(1000);

    let mut reader = Trickle { left: &bytes, calls: 0 };

    let mut step = [0_u8; 300];

    assert_eq!(
      fill(&mut reader, &mut step)?,
      300,
      "a short read is not the end of the file"
    );

    assert_eq!(step, bytes[..300]);

    let mut rest = [0_u8; 900];

    assert_eq!(
      fill(&mut reader, &mut rest)?,
      700,
      "only the end of the file leaves a step short"
    );

    // The same reader behind the whole loop: the hash is the plain one.
    let long = self::bytes(2 * SOURCE_STEP_MIN + 5);

    let mut reader = Trickle { left: &long, calls: 0 };

    let mut hasher = blake3::Hasher::new();
    let read = hash_rest(&mut reader, Path::new("trickle"), 0, 0, &mut hasher)?;

    assert_eq!((read, hasher.finalize()), (long.len() as u64, blake3::hash(&long)));

    Ok(())
  }

  #[test]
  fn a_file_is_hashed_to_its_real_end_whatever_size_was_expected() -> TestResult {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("grew.bin");
    let bytes = bytes(3 * SOURCE_STEP_MIN + 11);
    fs::write(&path, &bytes)?;

    // Expected empty, expected shorter, expected exactly, expected far longer: the bytes on disk decide.
    for expected in [0, 5, bytes.len() as u64, 1 << 40] {
      assert_eq!(
        hash_source(&path, expected)?,
        (bytes.len() as u64, Key::from(blake3::hash(&bytes))),
        "expected {expected}"
      );
    }

    Ok(())
  }

  #[test]
  fn the_rest_of_a_file_extends_a_hasher_that_holds_its_start() -> TestResult {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("rest.bin");
    let bytes = bytes(SOURCE_STEP + 3 * SOURCE_STEP_MIN);
    fs::write(&path, &bytes)?;

    // Starts on a step boundary, one byte off either side of one, and at the very end.
    for from in [0, 1, SOURCE_STEP - 1, SOURCE_STEP, SOURCE_STEP + 1, bytes.len()] {
      let mut file = File::open(&path)?;
      file.seek(SeekFrom::Start(from as u64))?;

      let mut hasher = blake3::Hasher::new();
      hasher.update(&bytes[..from]);

      let read = hash_rest(&mut file, &path, from as u64, bytes.len() as u64, &mut hasher)?;

      assert_eq!(read, (bytes.len() - from) as u64, "from {from}");
      assert_eq!(hasher.finalize(), blake3::hash(&bytes), "from {from}");
    }

    Ok(())
  }

  #[test]
  fn hash_files_keeps_the_order_it_was_given_and_names_a_missing_file() -> TestResult {
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("b"), b"bb")?;
    fs::write(dir.path().join("a"), b"a")?;

    let entries = hash_files(dir.path(), &["b".to_owned(), "a".to_owned()])?;

    assert_eq!(
      entries.iter().map(|e| (e.path.as_str(), e.bytes)).collect::<Vec<_>>(),
      [("b", 2), ("a", 1)]
    );

    assert_eq!(entries[0].blake3, Key::from(blake3::hash(b"bb")));

    let missing = hash_files(dir.path(), &["a".to_owned(), "gone".to_owned()]);
    assert!(matches!(missing, Err(StoreError::Io { path, .. }) if path.ends_with("gone")));

    Ok(())
  }
}
