//! Hash-while-writing: file writers that know their BLAKE3 the moment they finish, so nothing is read back to hash.

use std::io::{self, Write};

use blake3::hazmat::{ChainingValue, HasherExt, Mode, merge_subtrees_non_root, merge_subtrees_root};

use crate::key::Key;

/// Size of a header that is written last, after the body it describes: four BLAKE3 chunks (one 4 KiB page).
pub(crate) const HEADER_LEN: usize = 4 * blake3::CHUNK_LEN;

/// A writer that hashes and counts every byte passed through to `inner`.
#[derive(Debug)]
pub(crate) struct HashingWriter<W> {
  inner: W,
  hasher: blake3::Hasher,
}

impl<W: Write> HashingWriter<W> {
  pub(crate) fn new(inner: W) -> Self {
    Self {
      inner,
      hasher: blake3::Hasher::new(),
    }
  }

  /// The inner writer, the byte count and the BLAKE3 of everything written.
  pub(crate) fn finish(self) -> (W, u64, Key) {
    (self.inner, self.hasher.count(), self.hasher.finalize().into())
  }
}

impl<W: Write> Write for HashingWriter<W> {
  fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
    let written = self.inner.write(buf)?;
    self.hasher.update(&buf[..written]);
    Ok(written)
  }

  fn flush(&mut self) -> io::Result<()> {
    self.inner.flush()
  }
}

// BLAKE3 is a tree over 1 KiB chunks, and for any input longer than `HEADER_LEN` the first four chunks form a complete
// subtree; so do the aligned power-of-two ranges [4, 8), [8, 16), ... chunks after it. Hashing the body region by
// region and merging the header's subtree in at the end yields exactly `blake3::hash(header ++ body)`, with no reread.
/// BLAKE3 of `header ++ body` for a fixed-size header that is only known after the body has been streamed.
#[derive(Debug)]
pub(crate) struct HeaderLastHasher {
  /// Absolute offset where the current region starts; the region is as long as this offset.
  region_start: u64,
  /// Bytes already in the current region.
  filled: u64,
  current: blake3::Hasher,
  /// Chaining values of the completed regions, in order.
  done: Vec<ChainingValue>,
}

impl HeaderLastHasher {
  pub(crate) fn new() -> Self {
    let region_start = HEADER_LEN as u64;
    let mut current = blake3::Hasher::new();
    current.set_input_offset(region_start);
    Self {
      region_start,
      filled: 0,
      current,
      done: Vec::new(),
    }
  }

  /// Hashes the next bytes of the body.
  pub(crate) fn update(&mut self, mut data: &[u8]) {
    while !data.is_empty() {
      let room = usize::try_from(self.region_start - self.filled).unwrap_or(usize::MAX);
      let (now, rest) = data.split_at(room.min(data.len()));
      if now.len() >= 1 << 20 {
        self.current.update_rayon(now);
      } else {
        self.current.update(now);
      }
      self.filled += now.len() as u64;
      data = rest;
      if self.filled == self.region_start {
        self.done.push(self.current.finalize_non_root());
        self.region_start *= 2;
        self.filled = 0;
        self.current = blake3::Hasher::new();
        self.current.set_input_offset(self.region_start);
      }
    }
  }

  /// The BLAKE3 of `header ++ body`.
  pub(crate) fn finish(mut self, header: &[u8; HEADER_LEN]) -> Key {
    let last = if self.filled > 0 {
      self.current.finalize_non_root()
    } else if let Some(last) = self.done.pop() {
      // The body ended on a region boundary: its last region is the root's right child.
      last
    } else {
      return blake3::hash(header).into();
    };
    let mut left = blake3::Hasher::new().update(header).finalize_non_root();
    for region in &self.done {
      left = merge_subtrees_non_root(&left, region, Mode::Hash);
    }
    merge_subtrees_root(&left, &last, Mode::Hash).into()
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  fn bytes(len: usize) -> Vec<u8> {
    (0..len).map(|i| ((i * 31 + i / 997) % 251).to_le_bytes()[0]).collect()
  }

  #[test]
  fn header_last_hash_equals_the_plain_hash_of_the_whole_file() {
    let mut header = [0_u8; HEADER_LEN];
    header[..6].copy_from_slice(b"\x93NUMPY");
    let lengths = [
      0,
      1,
      1023,
      1024,
      1025,
      4095,
      4096,
      4097,
      8192,
      12_288,
      12_289,
      28_672,
      61_440,
      61_441,
      100_000,
      (1 << 21) + 4096 * 3 + 5,
    ];
    for len in lengths {
      let body = bytes(len);
      for step in [1, 7, 1000, 4096, 65_536, usize::MAX] {
        if step == 1 && len > 20_000 {
          continue;
        }
        let mut hasher = HeaderLastHasher::new();
        for piece in body.chunks(step.min(len.max(1))) {
          hasher.update(piece);
        }
        let mut whole = header.to_vec();
        whole.extend_from_slice(&body);
        assert_eq!(
          hasher.finish(&header),
          Key::from(blake3::hash(&whole)),
          "len {len}, step {step}"
        );
      }
    }
  }

  #[test]
  fn hashing_writer_counts_and_hashes_what_it_passes_on() -> io::Result<()> {
    let mut writer = HashingWriter::new(Vec::new());
    writer.write_all(b"hello ")?;
    writer.write_all(b"world")?;
    let (inner, count, key) = writer.finish();
    assert_eq!(inner, b"hello world");
    assert_eq!(count, 11);
    assert_eq!(key, Key::from(blake3::hash(b"hello world")));
    Ok(())
  }
}
