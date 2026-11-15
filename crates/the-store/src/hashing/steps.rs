//! The step rule both hashing writers share: bytes are hashed, and written, one whole aligned step at a time.

use std::io::{self, Write};

use super::hash_and_write;

// BLAKE3 hashes in parallel only along aligned power-of-two subtrees. A hasher fed pieces that end off such a boundary
// (an NPY body arrives in rows, 1,050,000 bytes say) is left aligned to a single chunk, and the calls that follow hash
// on far fewer cores. Hashing only whole, aligned steps and holding the rest keeps every step on every core, whatever
// piece sizes the caller writes. A larger step would hash a little faster and hold that much more per open writer.
/// Bytes hashed and written per step: a power of two, so in a span at least this long every step starts on a subtree
/// boundary.
pub(super) const STEP: usize = 1 << 20;

// The held bytes are the writer's only buffer: they wait here once, then go to the hasher and to the file in the same
// run, so no byte is copied twice. A file gets one write per step, or one per span shorter than a step (an NPY
// file's first regions). The buffer is sized to the current span's limit, so a writer whose spans grow towards a
// step (4 KiB, 8 KiB, ...) allocates once per span until it reaches a full step, at most twice a step in all.
/// The bytes of one span (a file, or one region of it) on their way to a hasher and a writer.
///
/// Whole steps go straight through; a remainder short of a step is held until the step fills, the span ends or the
/// caller flushes. Every byte is hashed once and written once, in order.
#[derive(Debug, Default)]
pub(super) struct Steps {
  /// Bytes neither hashed nor written yet: fewer than one step.
  held: Vec<u8>,
  /// Bytes of the current step that already went through, after a flush in the middle of a step; 0 otherwise.
  into_step: usize,
  /// Whether a write failed: the file no longer matches the hasher, so nothing more is accepted.
  failed: bool,
}

impl Steps {
  /// Takes the next bytes of the span: hashes and writes every whole step, holds the rest.
  ///
  /// # Arguments
  ///
  /// * `hasher` - the span's BLAKE3 state.
  /// * `data` - the bytes that follow those already taken; they must fit in the span.
  /// * `limit` - the most bytes this span can ever hold at once: one step, or the whole span if it is shorter. The
  ///   buffer is never larger.
  ///
  /// # Errors
  ///
  /// The error of `out`, and an error for every call after one failed.
  pub(super) fn absorb<W: Write + Send>(
    &mut self,
    hasher: &mut blake3::Hasher,
    mut data: &[u8],
    limit: usize,
    out: &mut W,
  ) -> io::Result<()> {
    self.usable()?;

    // Top up a step that is partly held, or partly gone after a flush in the middle of it.
    if !self.held.is_empty() || self.into_step > 0 {
      let missing = STEP - self.into_step - self.held.len();
      let (top_up, rest) = data.split_at(missing.min(data.len()));
      self.hold(top_up, limit);
      data = rest;

      if self.into_step + self.held.len() < STEP {
        return Ok(());
      }

      self.flush(hasher, out)?;
    }

    let (aligned, tail) = data.split_at(data.len() - data.len() % STEP);
    self.emit(hasher, aligned, out)?;
    self.hold(tail, limit);

    Ok(())
  }

  /// Hashes and writes whatever is held, leaving the buffer empty; later bytes still complete the same step.
  ///
  /// # Errors
  ///
  /// As [`Steps::absorb`].
  pub(super) fn flush<W: Write + Send>(&mut self, hasher: &mut blake3::Hasher, out: &mut W) -> io::Result<()> {
    self.usable()?;

    let held = std::mem::take(&mut self.held);
    let sent = self.emit(hasher, &held, out);

    self.into_step = (self.into_step + held.len()) % STEP;
    self.held = held;
    self.held.clear();

    sent
  }

  /// [`Steps::flush`], after which the next byte starts a new span (and so a new step).
  ///
  /// # Errors
  ///
  /// As [`Steps::absorb`].
  pub(super) fn end_span<W: Write + Send>(&mut self, hasher: &mut blake3::Hasher, out: &mut W) -> io::Result<()> {
    self.flush(hasher, out)?;
    self.into_step = 0;

    Ok(())
  }

  /// Hashes `run` and writes it, remembering a failure.
  fn emit<W: Write + Send>(&mut self, hasher: &mut blake3::Hasher, run: &[u8], out: &mut W) -> io::Result<()> {
    if run.is_empty() {
      return Ok(());
    }

    hash_and_write(hasher, run, out).inspect_err(|_| self.failed = true)
  }

  /// Appends `bytes` to the held ones, in a buffer of exactly `limit` bytes.
  fn hold(&mut self, bytes: &[u8], limit: usize) {
    if bytes.is_empty() {
      return;
    }

    if self.held.capacity() < limit {
      if self.held.is_empty() {
        // A fresh buffer, not a grown one: growing would copy the old capacity for nothing.
        self.held = Vec::with_capacity(limit);
      } else {
        self.held.reserve_exact(limit - self.held.len());
      }
    }

    self.held.extend_from_slice(bytes);
  }

  // After a failed write some bytes are hashed that the file may not hold, so a later success could return a hash
  // that describes no file.
  /// An error once a write has failed.
  fn usable(&self) -> io::Result<()> {
    if self.failed {
      return Err(io::Error::other("an earlier write to this file failed"));
    }

    Ok(())
  }

  /// Bytes the buffer can hold without growing.
  #[cfg(test)]
  pub(super) fn capacity(&self) -> usize {
    self.held.capacity()
  }
}
