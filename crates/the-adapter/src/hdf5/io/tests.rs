//! Tests of the block-cached reader: reads in order and out of order, and the cache's bound.

use std::io::Cursor as Bytes;

use super::*;

/// A source of `len` bytes, each its offset modulo 251, that records every read as (offset, length).
struct Logged {
  /// The bytes.
  inner: Bytes<Vec<u8>>,
  /// Every read so far: where it started and how many bytes it returned.
  reads: Vec<(u64, usize)>,
}

impl Read for Logged {
  fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
    let at = self.inner.position();
    let n = self.inner.read(buf)?;
    self.reads.push((at, n));

    Ok(n)
  }
}

impl Seek for Logged {
  fn seek(&mut self, to: SeekFrom) -> std::io::Result<u64> {
    self.inner.seek(to)
  }
}

/// A [`Logged`] source of `len` bytes with nothing read yet.
fn logged(len: usize) -> Logged {
  #[expect(clippy::cast_possible_truncation, reason = "modulo 251")]
  let bytes = (0..len).map(|i| (i % 251) as u8).collect();

  Logged {
    inner: Bytes::new(bytes),
    reads: Vec::new(),
  }
}

/// The `len` bytes a [`Logged`] source holds at `offset`.
fn expected(offset: u64, len: usize) -> Vec<u8> {
  #[expect(clippy::cast_possible_truncation, reason = "modulo 251")]
  (0..len).map(|i| ((offset as usize + i) % 251) as u8).collect()
}

#[test]
fn in_order_every_read_extends_the_prefix_and_bytes_match_wherever_they_come_from() {
  let len = 3 * to_usize(GAP_PIECE) + 12_345;
  let mut reader = Reader::new(logged(len), true).unwrap_or_else(|e| panic!("{e}"));
  let far = 2 * GAP_PIECE + 77;
  let mut raw = vec![0; 100_000];
  reader.read_into(far, &mut raw).unwrap_or_else(|e| panic!("{e}"));

  assert_eq!(raw, expected(far, raw.len()));

  // The block just before the far read was cached by the gap; a metadata read there needs no source read.
  let reads = reader.inner.reads.len();
  let near = far - 1000;

  assert_eq!(reader.bytes_ref(near, 64).ok(), Some(&expected(near, 64)[..]));
  assert_eq!(reader.inner.reads.len(), reads, "served from the cache the gap filled");

  // Spanning two blocks, and long enough to bypass the cache.
  let span = 5 * BLOCK - 10;
  assert_eq!(reader.bytes(span, 20).ok(), Some(expected(span, 20)));
  assert_eq!(reader.bytes(7, BLOCK + 3).ok(), Some(expected(7, to_usize(BLOCK) + 3)));

  let mut prefix = 0;

  for &(at, n) in &reader.inner.reads {
    if at <= prefix {
      prefix = prefix.max(at + n as u64);
    }
  }

  assert_eq!(
    prefix, reader.frontier,
    "every byte before the frontier was read in order"
  );

  assert!(reader.frontier >= far + raw.len() as u64);

  assert!(
    reader
      .inner
      .reads
      .iter()
      .all(|&(_, n)| n <= to_usize(GAP_PIECE) || n == raw.len()),
    "gaps are read in bounded pieces"
  );
}

#[test]
fn out_of_order_a_far_read_reads_only_its_own_bytes() {
  let mut reader = Reader::new(logged(1 << 20), false).unwrap_or_else(|e| panic!("{e}"));
  let mut raw = vec![0; 10];
  reader.read_into(900_000, &mut raw).unwrap_or_else(|e| panic!("{e}"));

  assert_eq!(raw, expected(900_000, 10));
  assert_eq!(reader.inner.reads, [(900_000, 10)]);
  assert_eq!(reader.bytes(10, 4).ok(), Some(expected(10, 4)));
  assert!(reader.read_into((1 << 20) - 4, &mut raw).is_err(), "past the end");
}

#[test]
fn the_cache_stays_bounded_and_evicts_the_least_recently_used_block() {
  let blocks = MAX_BLOCKS + 8;
  let mut reader = Reader::new(logged(blocks * to_usize(BLOCK)), false).unwrap_or_else(|e| panic!("{e}"));

  for b in 0..blocks as u64 {
    reader.bytes_ref(b * BLOCK, 8).unwrap_or_else(|e| panic!("{e}"));
    // Block 0 is used again after every other, so it is never the least recently used.
    reader.bytes_ref(0, 8).unwrap_or_else(|e| panic!("{e}"));
  }

  assert_eq!(reader.blocks.len(), MAX_BLOCKS);
  assert!(reader.blocks.contains_key(&0));
  assert!(!reader.blocks.contains_key(&BLOCK), "the oldest other block went first");
}

#[test]
fn a_long_metadata_read_does_not_keep_its_buffer_for_the_life_of_the_reader() {
  assert_eq!(KEPT_JOINED as u64, 4 * BLOCK);

  let long = 40 * BLOCK;
  let mut reader = Reader::new(logged(to_usize(64 * BLOCK)), false).unwrap_or_else(|e| panic!("{e}"));

  // A read this long bypasses the cache and is served from a buffer of its own length.
  assert_eq!(reader.bytes_ref(3, long).ok(), Some(&expected(3, to_usize(long))[..]));
  assert!(reader.joined.capacity() >= to_usize(long));

  // The next read finds the buffer free and gives it back.
  assert_eq!(reader.bytes_ref(10, 4).ok(), Some(&expected(10, 4)[..]));
  assert!(
    reader.joined.capacity() <= KEPT_JOINED,
    "{} bytes kept",
    reader.joined.capacity()
  );

  // A read that spans two blocks keeps its small buffer for the next one.
  let span = 5 * BLOCK - 10;
  assert_eq!(reader.bytes_ref(span, 20).ok(), Some(&expected(span, 20)[..]));

  let kept = reader.joined.capacity();
  assert!((20..=KEPT_JOINED).contains(&kept), "{kept} bytes kept");

  assert_eq!(
    reader.bytes_ref(7 * BLOCK - 4, 8).ok(),
    Some(&expected(7 * BLOCK - 4, 8)[..])
  );

  assert_eq!(reader.joined.capacity(), kept, "reused, not reallocated");
}

#[test]
fn a_range_is_checked_against_the_source_before_anything_is_read() {
  let reader = Reader::new(logged(1000), false).unwrap_or_else(|e| panic!("{e}"));

  assert!(reader.check(0, 1000).is_ok());
  assert!(reader.check(1000, 0).is_ok());

  assert!(matches!(
    reader.check(990, 11),
    Err(Hdf5Error::Malformed { offset: 990, .. })
  ));

  assert!(reader.check(u64::MAX, 2).is_err(), "an end that overflows");
  assert_eq!(reader.inner.reads, [], "nothing was read");
}
