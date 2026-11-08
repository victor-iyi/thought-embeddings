//! Random access over a `Read + Seek` source, and a bounds-checked cursor over the bytes it returns.
//!
//! HDF5 metadata is small and scattered (object headers, heaps, B-tree nodes), so small reads go through a cache of
//! aligned blocks; a large read (a chunk, a sample matrix) bypasses it, so the cache holds metadata, not samples.
//!
//! The engine's source fingerprints a file only while it is read in order, and rereads whatever a parse skipped to
//! finish the fingerprint. So a read past everything read so far first reads the gap, in order, and the fingerprint
//! is complete when the parse ends. An HDF5 parse still reads out of order: MATLAB's files hold the root's references
//! near their end, so the first gap is most of the file, and the parse's later reads behind it come back from the
//! operating system's cache, or from disk once more (2.03 bytes read per file byte on `resultsYDR_TSR.mat`).

use std::collections::{HashMap, VecDeque};
use std::io::{Read, Seek, SeekFrom};

use super::error::{Hdf5Error, Result};

/// Size of one cached block; reads at least this long bypass the cache.
const BLOCK: u64 = 64 * 1024;

// 16 MiB per open file: a struct-heavy MATLAB file revisits the same metadata blocks while its references are
// followed, and a bound keeps several files parsed at once from growing without limit.
/// Blocks the cache holds before it evicts the least recently used.
const MAX_BLOCKS: usize = 256;

/// A source read at absolute offsets through a bounded block cache.
pub(crate) struct Reader<R> {
  /// The source.
  inner: R,
  /// Where `inner` is positioned, so a sequential read does not seek.
  pos: u64,
  /// The source's length in bytes.
  len: u64,
  /// Cached blocks by their first offset.
  blocks: HashMap<u64, Box<[u8]>>,
  /// Cached block offsets, least recently used first.
  order: VecDeque<u64>,
  /// Every byte before this offset has been read in order from the start (the fingerprint's frontier).
  frontier: u64,
}

impl<R: Read + Seek> Reader<R> {
  /// Wraps `inner`, measuring its length.
  pub(crate) fn new(mut inner: R) -> Result<Self> {
    let len = inner
      .seek(SeekFrom::End(0))
      .map_err(|source| Hdf5Error::Io { offset: 0, source })?;

    Ok(Self {
      inner,
      pos: len,
      len,
      blocks: HashMap::new(),
      order: VecDeque::new(),
      frontier: 0,
    })
  }

  /// The source's length in bytes.
  pub(crate) fn len(&self) -> u64 {
    self.len
  }

  /// `len` bytes at absolute offset `offset`; a [`Hdf5Error::Malformed`] if they run past the end of the source.
  pub(crate) fn bytes(&mut self, offset: u64, len: u64) -> Result<Vec<u8>> {
    let end = offset.checked_add(len).filter(|&end| end <= self.len).ok_or_else(|| {
      Hdf5Error::malformed(
        offset,
        format!("{len} bytes run past the end of the {}-byte file", self.len),
      )
    })?;
    let mut out = vec![0; to_usize(len)];

    if len >= BLOCK {
      self.read_direct(offset, &mut out)?;

      return Ok(out);
    }

    let mut at = offset;
    while at < end {
      let start = at - at % BLOCK;
      let block = self.block(start)?;
      let from = to_usize(at - start);
      let take = (block.len() - from).min(to_usize(end - at));
      let into = to_usize(at - offset);
      out[into..into + take].copy_from_slice(&block[from..from + take]);
      at += take as u64;
    }

    Ok(out)
  }

  /// The cached block starting at `start`, read on first use.
  fn block(&mut self, start: u64) -> Result<&[u8]> {
    if self.blocks.contains_key(&start) {
      if let Some(at) = self.order.iter().position(|&b| b == start) {
        self.order.remove(at);
      }
      self.order.push_back(start);
    } else {
      let len = BLOCK.min(self.len - start);
      let mut data = vec![0; to_usize(len)].into_boxed_slice();
      self.read_direct(start, &mut data)?;
      self.insert(start, data);
    }

    Ok(self.blocks.get(&start).map_or(&[][..], |b| &b[..]))
  }

  /// Caches `data` as the block at `start`, evicting the least recently used block when full.
  fn insert(&mut self, start: u64, data: Box<[u8]>) {
    if self.blocks.contains_key(&start) {
      return;
    }
    if self.order.len() == MAX_BLOCKS
      && let Some(oldest) = self.order.pop_front()
    {
      self.blocks.remove(&oldest);
    }
    self.order.push_back(start);
    self.blocks.insert(start, data);
  }

  /// Reads, in order, every byte between the frontier and `to`, caching each whole aligned block it passes.
  fn catch_up(&mut self, to: u64) -> Result<()> {
    while self.frontier < to {
      let at = self.frontier;
      let next = (at - at % BLOCK + BLOCK).min(self.len);
      let mut data = vec![0; to_usize(next - at)].into_boxed_slice();
      self.read_raw(at, &mut data)?;
      self.frontier = next;
      if at.is_multiple_of(BLOCK) {
        self.insert(at, data);
      }
    }

    Ok(())
  }

  /// Fills `buf` from absolute offset `offset`, first reading in order any gap after the frontier.
  fn read_direct(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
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
