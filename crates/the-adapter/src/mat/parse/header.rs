//! The header that opens every non-empty `miMATRIX`: its array flags, dimensions and name.

use std::io::Read;

use super::MatrixHeader;
use crate::mat::error::{Malformed, Result};
use crate::mat::stream::{Stream, Tag};
use crate::mat::types::{ArrayClass, ArrayFlags, DataType, Dims};

// Every MATLAB array of up to four dims (nearly all of them) is read without a heap allocation, as `Dims` keeps four
// inline.
/// The most dimensions a matrix header decodes from a stack buffer.
const STACK_DIMS: usize = 4;

impl<S: Read> Stream<S> {
  /// Reads the array flags, dimensions and (when `keep_name`) the name of a matrix ending at `end`.
  ///
  /// # Arguments
  ///
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  /// * `keep_name` - Whether to decode the name (a top-level variable's); a nested array's name is skipped unread.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::UnexpectedType`] for a subelement of the wrong type,
  /// [`Malformed::UnknownClass`] for an unknown class code, [`Malformed::BadDims`] for missing or negative
  /// dimensions, and [`Malformed::DimsOverflow`] if their product overflows; else as [`Stream::read_tag`] and
  /// [`Stream::read_values`].
  ///
  /// [`MatError::Malformed`]: crate::mat::MatError::Malformed
  pub fn read_matrix_header(&mut self, end: u64, keep_name: bool) -> Result<MatrixHeader> {
    let tag = self.read_tag(end)?;

    if tag.dtype != DataType::UInt32.code() || tag.len != 8 || tag.small.is_some() {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "8-byte miUINT32 array flags",
        found: tag.dtype,
      }));
    }

    let words: [u8; 8] = self.read_array()?;
    let word = self.u32([words[0], words[1], words[2], words[3]]);
    let code = word.to_le_bytes();
    let class = ArrayClass::from_code(code[0]).ok_or_else(|| self.malformed(Malformed::UnknownClass(code[0])))?;
    let flags = ArrayFlags::from_byte(code[1]);

    let tag = self.read_tag(end)?;

    if tag.dtype != DataType::Int32.code() {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "miINT32 dimensions",
        found: tag.dtype,
      }));
    }

    let dims = if tag.len.is_multiple_of(4) && tag.len as usize <= 4 * STACK_DIMS {
      self.read_few_dims(&tag, end)?
    } else {
      let raw: Vec<i32> = self.read_all(&tag, end)?;

      if raw.is_empty() {
        return Err(self.malformed(Malformed::BadDims("no dimensions")));
      }

      let dims: Vec<u32> = raw
        .iter()
        .map(|&d| u32::try_from(d))
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| self.malformed(Malformed::BadDims("negative dimension")))?;

      Dims::new(&dims)
    };

    let numel = dims
      .checked_numel()
      .ok_or_else(|| self.malformed(Malformed::DimsOverflow))?;

    let tag = self.read_tag(end)?;

    if tag.dtype != DataType::Int8.code() && tag.dtype != DataType::UInt8.code() {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "miINT8 array name",
        found: tag.dtype,
      }));
    }

    let name = if keep_name {
      let bytes = self.read_scratch(&tag, end)?;
      let name = String::from_utf8_lossy(&bytes).into_owned();
      self.keep_scratch(bytes);

      name
    } else {
      self.skip_payload(&tag, end)?;
      String::new()
    };

    Ok(MatrixHeader {
      class,
      flags,
      dims,
      numel,
      name,
    })
  }

  /// Reads the dimensions of `tag`, a whole number of at most [`STACK_DIMS`] `miINT32`s, from a stack buffer.
  ///
  /// What [`Stream::read_all`] would read, without allocating.
  ///
  /// # Arguments
  ///
  /// * `tag` - The dimensions' tag, just read.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::BadDims`] for no or a negative dimension; else as
  /// [`Stream::read_exact`] and [`Stream::finish`].
  ///
  /// [`MatError::Malformed`]: crate::mat::MatError::Malformed
  fn read_few_dims(&mut self, tag: &Tag, end: u64) -> Result<Dims> {
    let len = tag.len as usize;
    let mut raw = [0_u8; 4 * STACK_DIMS];

    match tag.small {
      Some(inline) => raw[..len].copy_from_slice(&inline[..len]),
      None => self.read_exact(&mut raw[..len])?,
    }

    self.finish(tag, end)?;

    if len == 0 {
      return Err(self.malformed(Malformed::BadDims("no dimensions")));
    }

    let mut dims = [0_u32; STACK_DIMS];

    for (dim, &bytes) in dims.iter_mut().zip(raw[..len].as_chunks::<4>().0) {
      *dim = u32::try_from(self.u32(bytes).cast_signed())
        .map_err(|_| self.malformed(Malformed::BadDims("negative dimension")))?;
    }

    Ok(Dims::new(&dims[..len / 4]))
  }

  /// Skips the payload of `tag` (nothing, for a small element) and its padding.
  ///
  /// # Arguments
  ///
  /// * `tag` - The tag just read, whose payload is next.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  ///
  /// # Errors
  ///
  /// As [`Stream::skip`].
  fn skip_payload(&mut self, tag: &Tag, end: u64) -> Result<()> {
    if tag.small.is_none() {
      self.skip(u64::from(tag.len))?;
    }

    self.finish(tag, end)
  }
}
