//! Typed payloads: checking a payload's length against what its array promises, and reading it into a buffer.

use std::io::Read;

use super::{Element, Stream, Tag};
use crate::mat::error::{Malformed, Result};
use crate::mat::types::ByteOrder;

// Payloads up to this size are allocated whole; larger ones grow as bytes arrive, so a forged length in a tiny
// compressed element cannot make the reader allocate gigabytes before the input runs out.
/// The largest payload, in bytes, allocated in one piece before it is read (64 MiB).
const WHOLE_ALLOCATION: usize = 64 << 20;

// Field-name blocks and short texts are decoded into values of another type, so their bytes are only passing through.
// One buffer serves them all; a payload above this size gets a buffer of its own, so one large text does not pin its
// size for as long as the stream lives.
/// The largest payload, in bytes, read into the stream's reusable buffer (64 KiB).
const SCRATCH_LIMIT: usize = 64 << 10;

// The room doubles when it runs out, as a vector's own growth would have it, so a forged length costs at most twice
// the bytes that really arrived. Unlike a vector's own growth it never passes `n`: the finished buffer, which lives
// as long as the value it becomes, has no room it does not use.
/// How many more values a full buffer of `len` values gets room for, on its way to `n` values read `piece` at a time.
pub(super) fn room(len: usize, piece: usize, n: usize) -> usize {
  len.max(piece).min(n - len)
}

impl<S: Read> Stream<S> {
  /// Checks that the payload of `tag` is exactly `n` values of `T`, before any of it is read.
  ///
  /// # Arguments
  ///
  /// * `tag` - The payload's tag, just read.
  /// * `n` - The number of values the payload must hold.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::LengthMismatch`] if it is not (`found` is its value count, or its byte
  /// length when that is not a whole number of values).
  ///
  /// [`MatError::Malformed`]: crate::mat::MatError::Malformed
  pub fn expect_values<T: Element>(&self, tag: &Tag, n: usize) -> Result<()> {
    let size = size_of::<T>();
    let len = tag.len as usize;

    if !len.is_multiple_of(size) || len / size != n {
      let found = if len.is_multiple_of(size) { len / size } else { len };

      return Err(self.malformed(Malformed::LengthMismatch {
        expected: n as u64,
        found: found as u64,
      }));
    }

    Ok(())
  }

  /// Reads a payload of exactly `n` values of `T`, converted to native byte order, then its padding.
  ///
  /// Payloads above [`WHOLE_ALLOCATION`] grow as their bytes arrive, so a forged length runs out of input before it
  /// runs out of memory. Either way the buffer returned has room for exactly `n` values.
  ///
  /// # Arguments
  ///
  /// * `tag` - The payload's tag, just read; its length must be `n * size_of::<T>()` bytes.
  /// * `n` - The number of values the payload must hold.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of the enclosing element may
  ///   lie.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::LengthMismatch`] if the payload is not exactly `n` values (`found` is
  /// its value count, or its byte length when that is not a whole number of values); else as [`Stream::skip`].
  ///
  /// [`MatError::Malformed`]: crate::mat::MatError::Malformed
  pub fn read_values<T: Element>(&mut self, tag: &Tag, n: usize, end: u64) -> Result<Vec<T>> {
    self.expect_values::<T>(tag, n)?;

    let size = size_of::<T>();
    let len = tag.len as usize;

    let mut values = if let Some(inline) = tag.small {
      let mut values = vec![T::zeroed(); n];
      bytemuck::cast_slice_mut(&mut values).copy_from_slice(&inline[..len]);

      values
    } else if len <= WHOLE_ALLOCATION {
      let mut values = vec![T::zeroed(); n];
      self.read_exact(bytemuck::cast_slice_mut(&mut values))?;

      values
    } else {
      self.read_in_pieces(n, WHOLE_ALLOCATION / size)?
    };

    if self.order != ByteOrder::NATIVE && size > 1 {
      for value in &mut values {
        *value = value.swap();
      }
    }

    self.finish(tag, end)?;

    Ok(values)
  }

  /// Reads `n` values of `T` as stored (not yet in native byte order), `piece` values at a time.
  ///
  /// The buffer grows as the values arrive and ends with room for exactly `n`.
  ///
  /// # Arguments
  ///
  /// * `piece` - The most values read (and the most room added to an empty buffer) in one step; at least 1.
  ///
  /// # Errors
  ///
  /// As [`Stream::read_exact`].
  pub(super) fn read_in_pieces<T: Element>(&mut self, n: usize, piece: usize) -> Result<Vec<T>> {
    let mut values = Vec::new();

    while values.len() < n {
      let start = values.len();

      if start == values.capacity() {
        values.reserve_exact(room(start, piece, n));
      }

      values.resize(start + piece.min(n - start), T::zeroed());
      self.read_exact(bytemuck::cast_slice_mut(&mut values[start..]))?;
    }

    Ok(values)
  }

  /// Reads a payload of any length as bytes, then its padding.
  ///
  /// # Arguments
  ///
  /// * `tag` - The payload's tag, just read.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of the enclosing element may
  ///   lie.
  ///
  /// # Errors
  ///
  /// As [`Stream::skip`].
  pub fn read_bytes(&mut self, tag: &Tag, end: u64) -> Result<Vec<u8>> {
    self.read_values::<u8>(tag, tag.len as usize, end)
  }

  /// Reads a payload of any length as bytes into the stream's reusable buffer, then its padding; hands the buffer over.
  ///
  /// For bytes that are decoded into something else and dropped: give the buffer back with
  /// [`Stream::keep_scratch`] and the next call reuses its allocation. A payload above [`SCRATCH_LIMIT`] is read
  /// into a buffer of its own, as [`Stream::read_bytes`] reads it.
  ///
  /// # Arguments
  ///
  /// * `tag` - The payload's tag, just read.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of the enclosing element may
  ///   lie.
  ///
  /// # Errors
  ///
  /// As [`Stream::skip`].
  pub fn read_scratch(&mut self, tag: &Tag, end: u64) -> Result<Vec<u8>> {
    let len = tag.len as usize;

    if len > SCRATCH_LIMIT {
      return self.read_bytes(tag, end);
    }

    let mut bytes = std::mem::take(&mut self.scratch);
    bytes.clear();

    if let Some(inline) = tag.small {
      bytes.extend_from_slice(&inline[..len]);
    } else {
      bytes.resize(len, 0);
      self.read_exact(&mut bytes)?;
    }

    self.finish(tag, end)?;

    Ok(bytes)
  }

  /// Takes back the buffer [`Stream::read_scratch`] handed over, for its next call.
  ///
  /// A buffer above [`SCRATCH_LIMIT`] is dropped.
  ///
  /// # Arguments
  ///
  /// * `bytes` - The buffer, in any state: its contents are not kept, only its allocation.
  pub fn keep_scratch(&mut self, bytes: Vec<u8>) {
    if bytes.capacity() <= SCRATCH_LIMIT {
      self.scratch = bytes;
    }
  }

  /// Reads a payload of any whole number of `T`, then its padding.
  ///
  /// # Arguments
  ///
  /// * `tag` - The payload's tag, just read.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of the enclosing element may
  ///   lie.
  ///
  /// # Errors
  ///
  /// As [`Stream::read_values`]: a byte length that is not a multiple of `size_of::<T>()` is
  /// [`Malformed::LengthMismatch`].
  pub fn read_all<T: Element>(&mut self, tag: &Tag, end: u64) -> Result<Vec<T>> {
    let n = tag.len as usize / size_of::<T>();
    self.read_values(tag, n, end)
  }
}
