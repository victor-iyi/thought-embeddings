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
//! The engine's `Options::hash_beside_parse` (off by default) opens it so and hashes the file beside the parse.

mod cursor;

use std::collections::HashMap;
use std::io::{Read, Seek, SeekFrom};

pub(crate) use cursor::Cursor;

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

// A read that spans blocks is shorter than one block, and four blocks also keep the buffer of a read a few blocks
// long, such as a group's name heap. A longer read (a forged length may claim the whole file) gives its buffer back
// on the next read.
/// The most bytes the buffer for metadata reads that span blocks keeps allocated between two reads: four blocks.
const KEPT_JOINED: usize = 4 << 16;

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

  /// Checks that `len` bytes at absolute offset `offset` lie inside the source; a [`Hdf5Error::Malformed`] if not.
  pub(crate) fn check(&self, offset: u64, len: u64) -> Result<()> {
    self.end(offset, len).map(|_| ())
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

  /// `len` bytes of metadata at absolute offset `offset`, borrowed from the cache.
  ///
  /// Bytes that span blocks are joined in a reused buffer. A read past the end of the source is a
  /// [`Hdf5Error::Malformed`].
  pub(crate) fn bytes_ref(&mut self, offset: u64, len: u64) -> Result<&[u8]> {
    let end = self.end(offset, len)?;
    let start = offset - offset % BLOCK;

    // The last read's slice is no longer borrowed, so an oversized buffer it left behind can go.
    if self.joined.capacity() > KEPT_JOINED {
      self.joined = Vec::new();
    }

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

  /// Fills `buf` from absolute offset `offset` without caching it.
  ///
  /// This is for raw data, so samples never evict metadata. Bytes already cached (beside the header just read) are
  /// copied from the cache. A read past the end of the source is a [`Hdf5Error::Malformed`].
  pub(crate) fn read_into(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
    let end = self.end(offset, buf.len() as u64)?;

    if self.copy_cached(offset, end, buf) {
      return Ok(());
    }

    self.read_direct(offset, buf)
  }

  /// Copies `[offset, end)` into `buf` if every block it touches is cached; returns whether it did.
  ///
  /// Only a short range (at most one block long) is looked up.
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

  /// A `len`-byte buffer for a block about to be cached.
  ///
  /// When the cache is full, the least recently used block is evicted, and its buffer is reused if it is `len` bytes
  /// long.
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

  /// Reads, in order, every byte from the frontier to the end of the block holding `to - 1`.
  ///
  /// The whole aligned blocks among the last [`MAX_BLOCKS`] it passes are cached.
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

  /// Reads the gap from the frontier to `end` through `gap`, in pieces that end on block boundaries.
  ///
  /// Each whole aligned block that starts at or after `keep_from` is cached.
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

/// A length or count from the file as a `usize`, saturating (an allocation that large fails its bounds check first).
pub(crate) fn to_usize(value: u64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests;
