//! Random access over a `Read + Seek` source, and a bounds-checked cursor over the bytes it returns.
//!
//! HDF5 metadata is small and scattered (object headers, heaps, B-tree nodes), so metadata reads go through a cache of
//! aligned blocks and are served as borrowed slices. Raw data (a chunk, a contiguous sample matrix) is read with
//! [`Reader::read_into`], straight into the caller's buffer and never into the cache (only copied out of it when its
//! blocks are already cached), so the cache holds metadata, not samples.
//!
//! The engine's source fingerprints a file only while it is read in order, and rereads whatever a parse skipped to
//! finish the fingerprint. So, when the reader is opened in order, a read past everything read so far first reads the
//! gap, in order (in pieces of up to 8 MiB, which the source hashes on several threads), and the fingerprint is
//! complete when the parse ends. An HDF5 parse still reads out of order: MATLAB's files hold the root's references
//! near their end, so the first gap is most of the file, and the parse's later reads behind it come back from the
//! operating system's cache, or from disk once more: about twice the file's bytes are read (the `mat73_read` example
//! prints the count for any file). A caller that is not fingerprinting opens the reader out of order and skips the
//! gaps, reading a little more than the file's bytes.

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

use super::error::{Hdf5Error, Result};

/// Size of one cached block; metadata reads at least this long bypass the cache.
const BLOCK: u64 = 64 * 1024;

// 16 MiB per open file: a struct-heavy MATLAB file revisits the same metadata blocks while its references are
// followed, and a bound keeps several files parsed at once from growing without limit.
/// Blocks the cache holds before it evicts the least recently used.
const MAX_BLOCKS: usize = 256;

// At least the 1 MiB from which the store's hashing source hashes a read on several threads, and few enough reads to
// cross a gap of a gigabyte in about a hundred and fifty calls.
/// The largest piece a gap is read in, and so the gap buffer's bound.
const GAP_PIECE: u64 = 8 << 20;

/// One cached block and when it was last used.
struct Cached {
  /// The block's bytes.
  data: Box<[u8]>,
  /// The reader's tick at its last use.
  used: u64,
}

/// A source read at absolute offsets through a bounded block cache.
pub(crate) struct Reader<R> {
  /// The source.
  inner: R,
  /// Where `inner` is positioned, so a sequential read does not seek.
  pos: u64,
  /// The source's length in bytes.
  len: u64,
  /// Cached blocks by their first offset.
  blocks: HashMap<u64, Cached>,
  /// Counts cache uses, so the least recently used block is the one with the smallest tick.
  tick: u64,
  /// Every byte before this offset has been read in order from the start (the fingerprint's frontier).
  frontier: u64,
  /// Whether reads past the frontier first read the gap in order (for a source fingerprinted as it is read).
  in_order: bool,
  /// Reused for reading gaps; at most [`GAP_PIECE`] bytes.
  gap: Vec<u8>,
  /// Reused for metadata reads that span blocks or bypass the cache.
  joined: Vec<u8>,
}

impl<R: Read + Seek> Reader<R> {
  /// Wraps `inner`, measuring its length; `in_order` reads every gap before a read past it.
  pub(crate) fn new(mut inner: R, in_order: bool) -> Result<Self> {
    let len = inner
      .seek(SeekFrom::End(0))
      .map_err(|source| Hdf5Error::Io { offset: 0, source })?;

    Ok(Self {
      inner,
      pos: len,
      len,
      blocks: HashMap::with_capacity(MAX_BLOCKS),
      tick: 0,
      frontier: 0,
      in_order,
      gap: Vec::new(),
      joined: Vec::new(),
    })
  }

  /// The source's length in bytes.
  pub(crate) fn len(&self) -> u64 {
    self.len
  }

  /// The end of `len` bytes at `offset`, or a [`Hdf5Error::Malformed`] if they run past the end of the source.
  fn end(&self, offset: u64, len: u64) -> Result<u64> {
    offset.checked_add(len).filter(|&end| end <= self.len).ok_or_else(|| {
      Hdf5Error::malformed(
        offset,
        format!("{len} bytes run past the end of the {}-byte file", self.len),
      )
    })
  }

  /// `len` bytes at absolute offset `offset`, owned.
  pub(crate) fn bytes(&mut self, offset: u64, len: u64) -> Result<Vec<u8>> {
    self.bytes_ref(offset, len).map(<[u8]>::to_vec)
  }

  /// `N` bytes at absolute offset `offset`, copied out.
  pub(crate) fn array<const N: usize>(&mut self, offset: u64) -> Result<[u8; N]> {
    let mut out = [0; N];
    out.copy_from_slice(self.bytes_ref(offset, N as u64)?);

    Ok(out)
  }

  /// `len` bytes of metadata at absolute offset `offset`, borrowed from the cache (or a reused buffer when they span
  /// blocks); a [`Hdf5Error::Malformed`] if they run past the end of the source.
  pub(crate) fn bytes_ref(&mut self, offset: u64, len: u64) -> Result<&[u8]> {
    let end = self.end(offset, len)?;
    let start = offset - offset % BLOCK;

    if len == 0 {
      return Ok(&[]);
    }

    if len >= BLOCK {
      let mut joined = std::mem::take(&mut self.joined);
      joined.clear();
      joined.resize(to_usize(len), 0);

      let read = self.read_direct(offset, &mut joined);
      self.joined = joined;
      read?;

      return Ok(&self.joined);
    }

    // Almost every metadata read lies inside one block: served from it, uncopied.
    if end <= start + BLOCK {
      self.load(start)?;

      let from = to_usize(offset - start);

      return Ok(
        self
          .blocks
          .get(&start)
          .map_or(&[][..], |b| &b.data[from..from + to_usize(len)]),
      );
    }

    self.joined.clear();

    let mut at = offset;

    while at < end {
      let start = at - at % BLOCK;
      self.load(start)?;

      let block = self.blocks.get(&start).map_or(&[][..], |b| &b.data[..]);
      let from = to_usize(at - start);
      let take = (block.len() - from).min(to_usize(end - at));
      self.joined.extend_from_slice(&block[from..from + take]);
      at += take as u64;
    }

    Ok(&self.joined)
  }

  /// Fills `buf` from absolute offset `offset` without caching it: raw data, so samples never evict metadata (bytes
  /// already cached, beside the header just read, are copied from the cache); a [`Hdf5Error::Malformed`] if it runs
  /// past the end of the source.
  pub(crate) fn read_into(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
    let end = self.end(offset, buf.len() as u64)?;

    if self.copy_cached(offset, end, buf) {
      return Ok(());
    }

    self.read_direct(offset, buf)
  }

  /// Copies `[offset, end)` into `buf` if every block it touches is cached (it is short and its blocks are); whether
  /// it did.
  fn copy_cached(&self, offset: u64, end: u64, buf: &mut [u8]) -> bool {
    if buf.is_empty() || end - offset > BLOCK {
      return false;
    }

    let first = offset - offset % BLOCK;
    let last = (end - 1) - (end - 1) % BLOCK;

    let (Some(a), Some(b)) = (self.blocks.get(&first), self.blocks.get(&last)) else {
      return false;
    };

    let from = to_usize(offset - first);
    let split = (a.data.len() - from).min(buf.len());
    buf[..split].copy_from_slice(&a.data[from..from + split]);

    let rest = buf.len() - split;
    buf[split..].copy_from_slice(&b.data[..rest]);

    true
  }

  /// Makes the block starting at `start` cached and most recently used, reading it on first use.
  fn load(&mut self, start: u64) -> Result<()> {
    self.tick += 1;

    if let Some(block) = self.blocks.get_mut(&start) {
      block.used = self.tick;

      return Ok(());
    }

    let len = to_usize(BLOCK.min(self.len - start));
    let mut data = self.recycle(len);
    self.read_direct(start, &mut data)?;
    self.blocks.insert(start, Cached { data, used: self.tick });

    Ok(())
  }

  /// A `len`-byte buffer for a block about to be cached: the least recently used block's, evicted, when the cache is
  /// full and it is that long.
  fn recycle(&mut self, len: usize) -> Box<[u8]> {
    if self.blocks.len() >= MAX_BLOCKS
      && let Some(oldest) = self.blocks.iter().min_by_key(|(_, b)| b.used).map(|(&start, _)| start)
      && let Some(evicted) = self.blocks.remove(&oldest)
      && evicted.data.len() == len
    {
      return evicted.data;
    }

    vec![0; len].into_boxed_slice()
  }

  /// Caches a copy of `data` as the block at `start`, unless it is cached already.
  fn insert(&mut self, start: u64, data: &[u8]) {
    if self.blocks.contains_key(&start) {
      return;
    }

    let mut block = self.recycle(data.len());
    block.copy_from_slice(data);
    self.tick += 1;

    self.blocks.insert(
      start,
      Cached {
        data: block,
        used: self.tick,
      },
    );
  }

  /// Reads, in order, every byte between the frontier and the end of the block holding `to - 1`, caching the whole
  /// aligned blocks among the last [`MAX_BLOCKS`] it passes.
  fn catch_up(&mut self, to: u64) -> Result<()> {
    if self.frontier >= to {
      return Ok(());
    }

    let end = to.next_multiple_of(BLOCK).min(self.len);
    let keep_from = end.saturating_sub(MAX_BLOCKS as u64 * BLOCK);

    let mut gap = std::mem::take(&mut self.gap);
    let result = self.read_gap(end, keep_from, &mut gap);
    self.gap = gap;

    result
  }

  /// Reads the gap from the frontier to `end` through `gap`, in pieces ending on block boundaries, caching each whole
  /// aligned block that starts at or after `keep_from`.
  fn read_gap(&mut self, end: u64, keep_from: u64, gap: &mut Vec<u8>) -> Result<()> {
    while self.frontier < end {
      let at = self.frontier;
      let piece_end = ((at + GAP_PIECE) - (at + GAP_PIECE) % BLOCK).min(end);
      let n = to_usize(piece_end - at);

      if gap.len() < n {
        gap.resize(n, 0);
      }

      self.read_raw(at, &mut gap[..n])?;
      self.frontier = piece_end;

      let mut start = at.next_multiple_of(BLOCK).max(keep_from.next_multiple_of(BLOCK));

      while start < piece_end {
        let block_end = (start + BLOCK).min(self.len);
        self.insert(start, &gap[to_usize(start - at)..to_usize(block_end - at)]);
        start += BLOCK;
      }
    }

    Ok(())
  }

  /// Fills `buf` from absolute offset `offset`, first reading in order any gap after the frontier when in order.
  fn read_direct(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
    if !self.in_order {
      return self.read_raw(offset, buf);
    }

    self.catch_up(offset)?;
    self.read_raw(offset, buf)?;
    self.frontier = self.frontier.max(offset + buf.len() as u64);

    Ok(())
  }

  /// Fills `buf` from absolute offset `offset`, seeking only when the source is elsewhere.
  fn read_raw(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
    let io = |source| Hdf5Error::Io { offset, source };

    if self.pos != offset {
      self.inner.seek(SeekFrom::Start(offset)).map_err(io)?;
    }

    self.inner.read_exact(buf).map_err(io)?;
    self.pos = offset + buf.len() as u64;

    Ok(())
  }
}

/// A bounds-checked little-endian cursor over bytes read from absolute offset `base`.
pub(crate) struct Cursor<'a> {
  /// The bytes.
  buf: &'a [u8],
  /// The next byte to read.
  pos: usize,
  /// The absolute file offset of `buf[0]`, for errors.
  base: u64,
}

impl<'a> Cursor<'a> {
  /// A cursor at the start of `buf`, which was read from absolute offset `base`.
  pub(crate) fn new(buf: &'a [u8], base: u64) -> Self {
    Self { buf, pos: 0, base }
  }

  /// The absolute file offset of the next byte.
  pub(crate) fn offset(&self) -> u64 {
    self.base + self.pos as u64
  }

  /// Bytes left.
  pub(crate) fn remaining(&self) -> usize {
    self.buf.len() - self.pos
  }

  /// The next `n` bytes.
  pub(crate) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
    let end = self
      .pos
      .checked_add(n)
      .filter(|&end| end <= self.buf.len())
      .ok_or_else(|| Hdf5Error::malformed(self.offset(), format!("{n} bytes wanted, {} left", self.remaining())))?;

    let out = &self.buf[self.pos..end];
    self.pos = end;

    Ok(out)
  }

  /// Skips `n` bytes.
  pub(crate) fn skip(&mut self, n: usize) -> Result<()> {
    self.take(n).map(|_| ())
  }

  /// Skips to the next multiple of `align` bytes from the cursor's start.
  pub(crate) fn align(&mut self, align: usize) -> Result<()> {
    let pad = (align - self.pos % align) % align;

    self.skip(pad.min(self.remaining()))
  }

  /// One byte.
  pub(crate) fn u8(&mut self) -> Result<u8> {
    Ok(self.take(1)?[0])
  }

  /// A little-endian `u16`.
  pub(crate) fn u16(&mut self) -> Result<u16> {
    Ok(u16::from_le_bytes([self.u8()?, self.u8()?]))
  }

  /// A little-endian `u32`.
  pub(crate) fn u32(&mut self) -> Result<u32> {
    let b = self.take(4)?;

    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
  }

  /// A little-endian unsigned integer of `size` bytes (1 to 8): an address or a length.
  pub(crate) fn uint(&mut self, size: u8) -> Result<u64> {
    let at = self.offset();

    if !(1..=8).contains(&size) {
      return Err(Hdf5Error::unsupported(at, format!("{size}-byte addresses or lengths")));
    }

    let mut bytes = [0; 8];
    bytes[..usize::from(size)].copy_from_slice(self.take(usize::from(size))?);

    Ok(u64::from_le_bytes(bytes))
  }

  /// Checks that the next bytes are `signature`.
  pub(crate) fn expect(&mut self, signature: [u8; 4], what: &str) -> Result<()> {
    let at = self.offset();

    if *self.take(4)? != signature {
      return Err(Hdf5Error::malformed(at, format!("{what} signature missing")));
    }

    Ok(())
  }
}

/// A length or count from the file as a `usize`, saturating (an allocation that large fails its bounds check first).
pub(crate) fn to_usize(value: u64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
  use std::io::Cursor as Bytes;

  use super::*;

  /// A source of `len` bytes, each its offset modulo 251, that records every read as (offset, length).
  struct Logged {
    inner: Bytes<Vec<u8>>,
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

  fn logged(len: usize) -> Logged {
    #[expect(clippy::cast_possible_truncation, reason = "modulo 251")]
    let bytes = (0..len).map(|i| (i % 251) as u8).collect();

    Logged {
      inner: Bytes::new(bytes),
      reads: Vec::new(),
    }
  }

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
}
