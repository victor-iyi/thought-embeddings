//! Hash-while-writing: file writers that know their BLAKE3 the moment they finish, so nothing is read back to hash.
//!
//! Three shapes are covered. [`HashingWriter`] hashes a stream written front to back (a zstd blob, a plain file).
//! [`HeaderLastHasher`] hashes a file whose fixed-size header is written last, once the body it describes is complete
//! (an NPY array, whose leading dimension is known only at the end): it hashes the body as it streams and merges the
//! header in at the end, using BLAKE3's tree structure, so the result equals `blake3::hash(header ++ body)`.
//! [`write_parts`] writes a file whose bytes are all in memory already.
//!
//! All three hash on every core and write at the same time, and none holds more than one step of bytes. The two
//! streaming writers share one rule for that, in the `steps` module.
//!
//! Files that already exist are hashed here too: [`hash_files`] for files the store owns, [`hash_source`],
//! [`hash_rest`] and [`Store::hash_and_remember`](crate::Store::hash_and_remember) for files it does not.

mod files;
mod header_last;
mod steps;

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

pub(crate) use files::{copy_hashed, hash_files, hash_rest, hash_source};
pub(crate) use header_last::HeaderLastHasher;
use steps::{STEP, Steps};

use crate::error::{StoreError, io as io_error};
use crate::key::Key;

// Four chunks are a complete BLAKE3 subtree, which is what lets the header's hash be merged in after the body's.
/// Size in bytes of a header that is written last, after the body it describes: four BLAKE3 chunks (4,096 bytes).
pub(crate) const HEADER_LEN: usize = 4 * blake3::CHUNK_LEN;

// The size below which BLAKE3's documentation finds multithreading slower than one SIMD thread.
/// Shortest input worth hashing on every core.
const PARALLEL_MIN: usize = 128 << 10;

// A shorter run is hashed and written faster than a second thread can be handed half of the work.
/// Shortest run whose hashing and writing run at the same time, on two threads.
const OVERLAP_MIN: usize = 256 << 10;

/// Hashes `data` into `hasher`, after whatever it already holds, on every core when `data` is long enough to gain.
pub(crate) fn hash_into(hasher: &mut blake3::Hasher, data: &[u8]) {
  if data.len() >= PARALLEL_MIN {
    hasher.update_rayon(data);
  } else {
    hasher.update(data);
  }
}

/// Hashes `run` into `hasher` and writes the same bytes to `out`, both at once when the run is long enough.
///
/// All of `run` is written, or the call fails.
///
/// # Errors
///
/// The error of `out`. The bytes may be hashed even so, so the hasher no longer describes what `out` holds.
fn hash_and_write<W: Write + Send>(hasher: &mut blake3::Hasher, run: &[u8], out: &mut W) -> io::Result<()> {
  if run.len() >= OVERLAP_MIN {
    let ((), written) = rayon::join(|| hash_into(hasher, run), || out.write_all(run));

    written
  } else {
    hash_into(hasher, run);

    out.write_all(run)
  }
}

/// Creates the file `path` for writing, with any parent directories it needs.
///
/// # Errors
///
/// [`StoreError::Io`] if the file or a parent directory cannot be created.
pub(crate) fn create_file(path: &Path) -> Result<File, StoreError> {
  match File::create(path) {
    // Most files land in a directory that exists, so the parents are made only when the first try says they are
    // missing.
    Err(error) if error.kind() == io::ErrorKind::NotFound => {
      if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(io_error(parent))?;
      }

      File::create(path).map_err(io_error(path))
    }
    created => created.map_err(io_error(path)),
  }
}

/// Writes `parts`, one after another, as the whole of the new file `path`; returns its size and its BLAKE3.
///
/// The parts are the file's bytes in order (a header and a body, say). They are borrowed and go straight to the
/// hasher and the file: nothing is buffered or copied. Parent directories are created as needed.
///
/// # Errors
///
/// [`StoreError::Io`] if the file cannot be created or written.
pub(crate) fn write_parts(path: &Path, parts: &[&[u8]]) -> Result<(u64, Key), StoreError> {
  let mut file = create_file(path)?;
  let mut hasher = blake3::Hasher::new();

  let hash = |hasher: &mut blake3::Hasher| parts.iter().for_each(|part| hash_into(hasher, part));
  let write = |file: &mut File| parts.iter().try_for_each(|part| file.write_all(part));

  let written = if parts.iter().map(|part| part.len()).sum::<usize>() >= OVERLAP_MIN {
    rayon::join(|| hash(&mut hasher), || write(&mut file)).1
  } else {
    hash(&mut hasher);

    write(&mut file)
  };

  written.map_err(io_error(path))?;

  Ok((hasher.count(), hasher.finalize().into()))
}

/// A writer that hashes and counts every byte on its way to `inner`, a whole step at a time.
///
/// It is the only buffer the bytes need: up to one step is held, then hashed on every core while it is written.
#[derive(Debug)]
pub(crate) struct HashingWriter<W> {
  /// Where the bytes go.
  inner: W,
  /// BLAKE3 state over every byte passed on to `inner`; its count is the byte count.
  hasher: blake3::Hasher,
  /// The bytes still held, short of a step.
  steps: Steps,
}

impl<W: Write + Send> HashingWriter<W> {
  /// Wraps `inner`, with nothing hashed yet; [`HashingWriter::finish`] hands `inner` back.
  pub(crate) fn new(inner: W) -> Self {
    Self {
      inner,
      hasher: blake3::Hasher::new(),
      steps: Steps::default(),
    }
  }

  /// Passes on what is still held, then returns the inner writer (not flushed), the number of bytes it was given
  /// and their BLAKE3.
  ///
  /// # Errors
  ///
  /// The error of the inner writer, now or from an earlier write.
  pub(crate) fn finish(mut self) -> io::Result<(W, u64, Key)> {
    self.steps.flush(&mut self.hasher, &mut self.inner)?;

    Ok((self.inner, self.hasher.count(), self.hasher.finalize().into()))
  }
}

impl<W: Write + Send> Write for HashingWriter<W> {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    self.steps.absorb(&mut self.hasher, buf, STEP, &mut self.inner)?;

    Ok(buf.len())
  }

  fn flush(&mut self) -> io::Result<()> {
    self.steps.flush(&mut self.hasher, &mut self.inner)?;

    self.inner.flush()
  }
}

#[cfg(test)]
mod tests;
