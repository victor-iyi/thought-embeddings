//! Hash-while-writing: file writers that know their BLAKE3 the moment they finish, so nothing is read back to hash.
//!
//! Two shapes are covered. [`HashingWriter`] hashes a stream written front to back (a zstd blob). [`HeaderLastHasher`]
//! hashes a file whose fixed-size header is written last, over a placeholder, once the body it describes is complete
//! (an NPY array, whose leading dimension is known only at the end): it hashes the body as it streams and merges the
//! header in at the end, using BLAKE3's tree structure, so the result equals `blake3::hash(header ++ body)`.

use std::io::{self, Write};

use blake3::hazmat::{ChainingValue, HasherExt, Mode, merge_subtrees_non_root, merge_subtrees_root};

use crate::key::Key;

// Four chunks are a complete BLAKE3 subtree, which is what lets the header's hash be merged in after the body's.
/// Size in bytes of a header that is written last, after the body it describes: four BLAKE3 chunks (one 4 KiB page).
pub(crate) const HEADER_LEN: usize = 4 * blake3::CHUNK_LEN;

/// A writer that hashes and counts every byte passed through to `inner`.
#[derive(Debug)]
pub(crate) struct HashingWriter<W> {
  /// Where the bytes go.
  inner: W,
  /// BLAKE3 state over every byte `inner` accepted; its count is the byte count.
  hasher: blake3::Hasher,
}

impl<W: Write> HashingWriter<W> {
  /// Wraps `inner`, with nothing hashed yet.
  ///
  /// # Arguments
  ///
  /// * `inner` - the writer that receives the bytes; owned until [`HashingWriter::finish`] hands it back.
  pub(crate) fn new(inner: W) -> Self {
    Self {
      inner,
      hasher: blake3::Hasher::new(),
    }
  }

  /// The inner writer (not flushed), the number of bytes it accepted and their BLAKE3.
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
  /// BLAKE3 state over the current region, with its input offset set to `region_start`.
  current: blake3::Hasher,
  /// Chaining values of the completed regions, in order.
  done: Vec<ChainingValue>,
  /// Bytes of the current region not yet hashed: fewer than one step, held until a step boundary or the region's end.
  pending: Vec<u8>,
}

// BLAKE3 hashes in parallel only along aligned power-of-two subtrees, and a hasher fed pieces that end off such a
// boundary (an NPY body arrives in rows, 1,050,000 bytes say) is left aligned to a single chunk: on 1 GiB in 1.05 MB
// pieces, `update_rayon` on one hasher took 0.226 s against 0.060 s for the same bytes in one call. Hashing only
// whole, aligned steps and holding the rest restores most of it: this hasher then took 0.099 s with 1 MiB steps
// (0.187 s with 64 KiB, 0.090 s with 4 MiB, which holds four times the memory per open writer).
/// Bytes hashed per step: a power of two, so in a region at least this long every step starts on a subtree boundary.
const STEP: usize = 1 << 20;

// The size below which BLAKE3's documentation finds multithreading slower than one SIMD thread.
/// Shortest input worth hashing on every core.
const PARALLEL_MIN: usize = 128 << 10;

/// Hashes `data` into `hasher`, on every core when it is long enough to gain from it.
///
/// # Arguments
///
/// * `hasher` - the state to extend; the bytes follow whatever it already holds.
/// * `data` - the bytes to hash.
fn hash_into(hasher: &mut blake3::Hasher, data: &[u8]) {
  if data.len() >= PARALLEL_MIN {
    hasher.update_rayon(data);
  } else {
    hasher.update(data);
  }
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
      pending: Vec::new(),
    }
  }

  /// Hashes the next bytes of the body, in any piece sizes: the result depends only on the bytes, in order.
  ///
  /// # Arguments
  ///
  /// * `data` - the body bytes that follow those already given; may be empty.
  pub(crate) fn update(&mut self, mut data: &[u8]) {
    while !data.is_empty() {
      let room = usize::try_from(self.region_start - self.filled).unwrap_or(usize::MAX);
      let (now, rest) = data.split_at(room.min(data.len()));
      self.absorb(now);
      self.filled += now.len() as u64;
      data = rest;

      if self.filled == self.region_start {
        self.flush_pending();
        self.done.push(self.current.finalize_non_root());
        self.region_start *= 2;
        self.filled = 0;
        self.current = blake3::Hasher::new();
        self.current.set_input_offset(self.region_start);
      }
    }
  }

  /// Hashes `data`, all inside the current region, in whole steps; a remainder short of a step waits in `pending`.
  ///
  /// # Arguments
  ///
  /// * `data` - bytes that fit in what is left of the current region; [`HeaderLastHasher::update`] splits at
  ///   region boundaries before calling this.
  fn absorb(&mut self, mut data: &[u8]) {
    // A region shorter than a step is held whole and hashed when it ends; a longer one is a power of two at least a
    // step long, so it starts on a step boundary.
    if !self.pending.is_empty() {
      let take = (STEP - self.pending.len()).min(data.len());
      self.pending.extend_from_slice(&data[..take]);
      data = &data[take..];

      if self.pending.len() < STEP {
        return;
      }

      self.flush_pending();
    }

    let whole = data.len() - data.len() % STEP;
    let (aligned, tail) = data.split_at(whole);
    hash_into(&mut self.current, aligned);
    self.pending.extend_from_slice(tail);
  }

  /// Hashes whatever `pending` holds.
  fn flush_pending(&mut self) {
    hash_into(&mut self.current, &self.pending);
    self.pending.clear();
  }

  /// The BLAKE3 of `header ++ body`, where the body is every byte given to [`HeaderLastHasher::update`].
  ///
  /// # Arguments
  ///
  /// * `header` - the final header, exactly as it is written over the placeholder at the start of the file.
  pub(crate) fn finish(mut self, header: &[u8; HEADER_LEN]) -> Key {
    self.flush_pending();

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
      // Reaches the [8 MiB, 16 MiB) region, where whole multi-step runs hash in place on every core.
      (9 << 20) + 77,
    ];

    for len in lengths {
      let body = bytes(len);

      for step in [1, 7, 1000, 4096, 65_536, 65_537, 1_050_000, usize::MAX] {
        if (step == 1 && len > 20_000) || (step < 4096 && len > 1 << 22) {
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

  /// A writer that takes at most three bytes per call and counts its flushes.
  #[derive(Default)]
  struct Trickle {
    taken: Vec<u8>,
    flushes: usize,
  }

  impl Write for Trickle {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
      let take = buf.len().min(3);
      self.taken.extend_from_slice(&buf[..take]);

      Ok(take)
    }

    fn flush(&mut self) -> io::Result<()> {
      self.flushes += 1;
      Ok(())
    }
  }

  #[test]
  fn a_short_write_hashes_only_the_bytes_the_inner_writer_took() -> io::Result<()> {
    let mut writer = HashingWriter::new(Trickle::default());
    assert_eq!(writer.write(b"abcdef")?, 3);

    writer.flush()?;

    let (inner, count, key) = writer.finish();
    assert_eq!(inner.taken, b"abc");
    assert_eq!(inner.flushes, 1, "flush reaches the inner writer");
    assert_eq!(count, 3);
    assert_eq!(key, Key::from(blake3::hash(b"abc")));

    Ok(())
  }

  #[test]
  fn an_empty_body_hashes_as_the_header_alone_and_empty_updates_change_nothing() {
    let header = [7_u8; HEADER_LEN];

    assert_eq!(
      HeaderLastHasher::new().finish(&header),
      Key::from(blake3::hash(&header))
    );

    let mut hasher = HeaderLastHasher::new();
    hasher.update(&[]);
    hasher.update(b"x");
    hasher.update(&[]);

    let mut whole = header.to_vec();
    whole.push(b'x');

    assert_eq!(hasher.finish(&header), Key::from(blake3::hash(&whole)));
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
