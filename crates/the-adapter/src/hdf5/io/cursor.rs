//! A bounds-checked little-endian cursor over bytes read from a known file offset.

use crate::hdf5::error::{Hdf5Error, Result};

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
