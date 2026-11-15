//! BLAKE3 of a file whose header is written last, hashed while the body streams out.

use std::io::{self, Write};

use blake3::hazmat::{ChainingValue, HasherExt, Mode, merge_subtrees_non_root, merge_subtrees_root};

use super::HEADER_LEN;
use super::steps::{STEP, Steps};
use crate::key::Key;

// BLAKE3 is a tree over 1 KiB chunks, and for any input longer than `HEADER_LEN` the first four chunks form a complete
// subtree; so do the aligned power-of-two ranges [4, 8), [8, 16), ... chunks after it. Hashing the body region by
// region and merging the header's subtree in at the end yields exactly `blake3::hash(header ++ body)`, with no reread.
/// BLAKE3 of `header ++ body` for a fixed-size header that is only known after the body has been streamed.
///
/// The body passes through on its way to the file: [`HeaderLastHasher::update_through`] hashes it and writes it, a
/// whole step at a time, so the writer needs no buffer of its own.
#[derive(Debug)]
pub(crate) struct HeaderLastHasher {
  /// Absolute offset where the current region starts; the region is as long as this offset.
  region_start: u64,
  /// Bytes already in the current region.
  filled: u64,
  /// BLAKE3 state over the current region, with its input offset set to `region_start`.
  current: blake3::Hasher,
  /// Chaining values of the completed regions, in order.
  done: Vec<ChainingValue>,
  /// Bytes of the current region still held, short of a step. A region shorter than a step is held whole.
  steps: Steps,
}

impl HeaderLastHasher {
  /// A hasher for a body that starts right after a [`HEADER_LEN`]-byte header, with nothing hashed yet.
  pub(crate) fn new() -> Self {
    let region_start = HEADER_LEN as u64;
    let mut current = blake3::Hasher::new();
    current.set_input_offset(region_start);

    Self {
      region_start,
      filled: 0,
      current,
      done: Vec::new(),
      steps: Steps::default(),
    }
  }

  /// Hashes the next bytes of the body and writes them to `out`, in any piece sizes: the hash and the bytes written
  /// depend only on the bytes given, in order.
  ///
  /// Up to one step of bytes is held back, neither hashed nor written, until the step fills or
  /// [`HeaderLastHasher::finish`] passes it on.
  ///
  /// # Arguments
  ///
  /// * `data` - the body bytes that follow those already given; may be empty.
  /// * `out` - the file, positioned where the next body byte belongs.
  ///
  /// # Errors
  ///
  /// The error of `out`. After one, every later call fails too: the file no longer matches the hasher.
  pub(crate) fn update_through<W: Write + Send>(&mut self, mut data: &[u8], out: &mut W) -> io::Result<()> {
    while !data.is_empty() {
      let room = usize::try_from(self.region_start - self.filled).unwrap_or(usize::MAX);
      let (now, rest) = data.split_at(room.min(data.len()));

      // A region is a power of two long: one shorter than a step is held whole and hashed when it ends, and a longer
      // one starts on a step boundary.
      let limit = usize::try_from(self.region_start).map_or(STEP, |region| region.min(STEP));
      self.steps.absorb(&mut self.current, now, limit, out)?;
      self.filled += now.len() as u64;
      data = rest;

      if self.filled == self.region_start {
        self.steps.end_span(&mut self.current, out)?;
        self.done.push(self.current.finalize_non_root());
        self.region_start *= 2;
        self.filled = 0;
        self.current = blake3::Hasher::new();
        self.current.set_input_offset(self.region_start);
      }
    }

    Ok(())
  }

  /// Writes the body bytes still held to `out` and returns the BLAKE3 of `header ++ body`, where the body is every
  /// byte given to [`HeaderLastHasher::update_through`].
  ///
  /// # Arguments
  ///
  /// * `header` - the final header, exactly as the caller then writes it at the start of the file.
  /// * `out` - the file, positioned where the next body byte belongs.
  ///
  /// # Errors
  ///
  /// The error of `out`, now or from an earlier write.
  pub(crate) fn finish<W: Write + Send>(mut self, header: &[u8; HEADER_LEN], out: &mut W) -> io::Result<Key> {
    self.steps.flush(&mut self.current, out)?;

    let last = if self.filled > 0 {
      self.current.finalize_non_root()
    } else if let Some(last) = self.done.pop() {
      // The body ended on a region boundary: its last region is the root's right child.
      last
    } else {
      return Ok(blake3::hash(header).into());
    };

    let mut left = blake3::Hasher::new().update(header).finalize_non_root();

    for region in &self.done {
      left = merge_subtrees_non_root(&left, region, Mode::Hash);
    }

    Ok(merge_subtrees_root(&left, &last, Mode::Hash).into())
  }

  /// Bytes the held-bytes buffer can take without growing.
  #[cfg(test)]
  pub(super) fn held_capacity(&self) -> usize {
    self.steps.capacity()
  }
}
