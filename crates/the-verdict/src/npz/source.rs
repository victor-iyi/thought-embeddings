//! Where an archive's bytes are read from, by position: bytes held in memory, or a file kept open, read without a
//! shared cursor so clones and threads read side by side.

use std::fs::File;
use std::io::{self, Read};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The bytes behind an archive.
#[derive(Clone, Debug)]
enum Bytes {
  /// Held in memory, shared by clones: never copied.
  Held(Arc<Vec<u8>>),
  /// A file kept open for the archive's life.
  Open(Arc<File>),
}

/// An archive's bytes, their length, and how many were read.
#[derive(Clone, Debug)]
pub(super) struct Source {
  /// The bytes.
  bytes: Bytes,
  /// Their length.
  len: usize,
  /// Bytes read from the source so far, over every clone.
  read: Arc<AtomicUsize>,
}

impl Source {
  /// Bytes held in memory.
  pub(super) fn held(bytes: Vec<u8>) -> Self {
    Self {
      len: bytes.len(),
      bytes: Bytes::Held(Arc::new(bytes)),
      read: Arc::default(),
    }
  }

  /// A file of `len` bytes, kept open.
  pub(super) fn open(file: File, len: usize) -> Self {
    Self {
      bytes: Bytes::Open(Arc::new(file)),
      len,
      read: Arc::default(),
    }
  }

  /// The length of the archive.
  pub(super) fn len(&self) -> usize {
    self.len
  }

  /// The bytes when they are held in memory, to borrow from.
  pub(super) fn held_bytes(&self, start: usize, len: usize) -> Option<&[u8]> {
    match &self.bytes {
      Bytes::Held(bytes) => {
        let slice = bytes.get(start..start.checked_add(len)?)?;

        self.read.fetch_add(len, Ordering::Relaxed);

        Some(slice)
      }
      Bytes::Open(_) => None,
    }
  }

  /// Bytes read from the source so far.
  #[cfg(test)]
  pub(super) fn bytes_read(&self) -> usize {
    self.read.load(Ordering::Relaxed)
  }

  /// Fills `out` with the bytes from `at`.
  ///
  /// # Errors
  ///
  /// [`io::ErrorKind::UnexpectedEof`] when the archive ends first; the file's own read errors.
  pub(super) fn read_at(&self, at: usize, out: &mut [u8]) -> io::Result<()> {
    self.read.fetch_add(out.len(), Ordering::Relaxed);

    match &self.bytes {
      Bytes::Held(bytes) => {
        let found = at
          .checked_add(out.len())
          .and_then(|end| bytes.get(at..end))
          .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;

        out.copy_from_slice(found);

        Ok(())
      }
      Bytes::Open(file) => read_file_at(file, at as u64, out),
    }
  }

  /// A reader of the `len` bytes from `start`, read by position as it is read.
  pub(super) fn reader(&self, start: usize, len: usize) -> Span<'_> {
    Span {
      source: self,
      at: start,
      end: start.saturating_add(len),
    }
  }
}

// A positional read needs no cursor, so readers of one file never lock around a shared seek.
/// Fills `out` from byte `at` of `file`.
#[cfg(unix)]
fn read_file_at(file: &File, at: u64, out: &mut [u8]) -> io::Result<()> {
  std::os::unix::fs::FileExt::read_exact_at(file, out, at)
}

// Windows has no exact positional read: `seek_read` reads some bytes at an offset (and moves the cursor, which no read
// here relies on), so it is called until `out` is full.
/// Fills `out` from byte `at` of `file`.
#[cfg(windows)]
fn read_file_at(file: &File, at: u64, out: &mut [u8]) -> io::Result<()> {
  let mut done = 0;

  while done < out.len() {
    match std::os::windows::fs::FileExt::seek_read(file, &mut out[done..], at + done as u64) {
      Ok(0) => return Err(io::Error::from(io::ErrorKind::UnexpectedEof)),
      Ok(read) => done += read,
      Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
      Err(error) => return Err(error),
    }
  }

  Ok(())
}

/// A run of an archive's bytes, read in order by position.
pub(super) struct Span<'a> {
  /// The archive.
  source: &'a Source,
  /// The next byte.
  at: usize,
  /// One past the last byte.
  end: usize,
}

impl Read for Span<'_> {
  fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
    let count = out.len().min(self.end - self.at);

    if count == 0 {
      return Ok(0);
    }

    self.source.read_at(self.at, &mut out[..count])?;
    self.at += count;

    Ok(count)
  }
}
