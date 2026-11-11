//! A positioned reader over one top-level element's data: tags, padding, typed payloads and the current path.
//!
//! [`Stream`] counts the bytes it consumes, so every error it raises carries its offset, and keeps the MATLAB path
//! of the value being read ([`Segment`]s), so every error also names that value.

use std::fmt::Write as _;
use std::io::{self, Read};

use super::error::{Location, Malformed, MatError, Result};
use super::types::{ByteOrder, DataType};

// Payloads up to this size are allocated whole; larger ones grow as bytes arrive, so a forged length in a tiny
// compressed element cannot make the reader allocate gigabytes before the input runs out.
/// The largest payload, in bytes, allocated in one piece before it is read (64 MiB).
const WHOLE_ALLOCATION: usize = 64 << 20;

/// A data element tag: the 8 bytes (or, for a small data element, 4) before every payload.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Tag {
  /// The type code.
  pub dtype: u32,
  /// The payload length in bytes (excluding padding).
  pub len: u32,
  /// The payload of a small data element, packed into the tag.
  pub small: Option<[u8; 4]>,
}

impl Tag {
  /// The data type, if the code is a known one.
  pub fn data_type(&self) -> Option<DataType> {
    DataType::from_code(self.dtype)
  }
}

/// One step of the MATLAB path to the value being read.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Segment {
  /// An element of a struct array; a `1x1` array prints no index.
  Element {
    /// The element's linear index, from 0 (printed from 1, as MATLAB does).
    index: usize,
    /// Whether the array has one element, so the path reads `s.f` rather than `s(1).f`.
    single: bool,
  },
  /// A field of the struct whose names are at `level` of [`Stream::names`].
  Field {
    /// The struct's position in [`Stream::names`], outermost first.
    level: usize,
    /// The field's position in that struct's names.
    index: usize,
  },
  /// Element `index` of a cell array.
  Cell(usize),
}

/// A value type that can be read straight from payload bytes (every MAT numeric storage type).
pub(crate) trait Element: bytemuck::Pod {
  /// Reverses the byte order.
  #[must_use]
  fn swap(self) -> Self;
}

/// Implements [`Element`] for integer types, whose byte swap is [`u32::swap_bytes`] and its kin.
macro_rules! int_element {
  ($($t:ty),*) => {$(
    impl Element for $t {
      fn swap(self) -> Self {
        self.swap_bytes()
      }
    }
  )*};
}

int_element!(i8, u8, i16, u16, i32, u32, i64, u64);

impl Element for f32 {
  fn swap(self) -> Self {
    Self::from_bits(self.to_bits().swap_bytes())
  }
}

impl Element for f64 {
  fn swap(self) -> Self {
    Self::from_bits(self.to_bits().swap_bytes())
  }
}

/// A positioned reader over a top-level element's (possibly inflated) data.
///
/// Offsets are in the element's own coordinates: 0 is the first byte after the top-level tag (of the inflated data,
/// for a compressed element).
pub(crate) struct Stream<S> {
  /// The element's data.
  src: S,
  /// Bytes consumed from `src`.
  pos: u64,
  /// The file's byte order.
  order: ByteOrder,
  /// File offset of the top-level element's tag.
  element: u64,
  /// Whether the element is `miCOMPRESSED`, so offsets count inflated bytes.
  compressed: bool,
  /// The top-level variable's name, the root of every path.
  pub name: String,
  /// The path from the variable to the value being read, outermost first.
  pub path: Vec<Segment>,
  /// Field names of the structs being read, outermost first; `Segment::Field` points into it.
  pub names: Vec<Vec<String>>,
}

impl<S: Read> Stream<S> {
  /// A stream at offset 0 of an element's data, with an empty path.
  ///
  /// # Arguments
  ///
  /// * `src` - The element's data, after its top-level tag (inflated, for a compressed element).
  /// * `order` - The file's byte order.
  /// * `element` - The file offset of the element's tag, for error locations.
  /// * `compressed` - Whether `src` is inflated from an `miCOMPRESSED` element.
  pub fn new(src: S, order: ByteOrder, element: u64, compressed: bool) -> Self {
    Self {
      src,
      pos: 0,
      order,
      element,
      compressed,
      name: String::new(),
      path: Vec::new(),
      names: Vec::new(),
    }
  }

  /// Bytes consumed so far: the offset, in the element's own coordinates, of the next byte to read.
  pub fn pos(&self) -> u64 {
    self.pos
  }

  /// The underlying reader.
  pub fn get_ref(&self) -> &S {
    &self.src
  }

  /// The current location, with the path rendered MATLAB-style.
  pub fn location(&self) -> Location {
    let mut path = self.name.clone();

    for segment in &self.path {
      // Writing to a String cannot fail.
      let _ = match *segment {
        Segment::Element { single: true, .. } => Ok(()),
        Segment::Element { index, single: false } => write!(path, "({})", index + 1),
        Segment::Field { level, index } => {
          let name = self
            .names
            .get(level)
            .and_then(|names| names.get(index))
            .map_or("?", String::as_str);

          write!(path, ".{name}")
        }
        Segment::Cell(index) => write!(path, "{{{}}}", index + 1),
      };
    }

    Location {
      element: self.element,
      offset: self.pos,
      compressed: self.compressed,
      path,
    }
  }

  /// A [`MatError::Malformed`] of `kind` at the current location.
  ///
  /// # Arguments
  ///
  /// * `kind` - The structural rule the input broke.
  pub fn malformed(&self, kind: Malformed) -> MatError {
    MatError::Malformed {
      kind,
      at: Box::new(self.location()),
    }
  }

  /// An I/O error at the current location, classified by [`MatError::from_io`].
  ///
  /// # Arguments
  ///
  /// * `error` - The error the underlying reader returned.
  pub fn io_error(&self, error: io::Error) -> MatError {
    MatError::from_io(error, self.location())
  }

  /// Fills `buf` from the stream and advances the offset past it.
  ///
  /// # Arguments
  ///
  /// * `buf` - Filled completely, or the call fails (the offset then stays where it was).
  ///
  /// # Errors
  ///
  /// [`MatError::Truncated`] if the input ends first, [`MatError::Corrupt`] if a compressed element does not inflate,
  /// and [`MatError::Io`] if reading fails otherwise; each at the current [`Location`].
  pub fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
    if let Err(error) = self.src.read_exact(buf) {
      return Err(self.io_error(error));
    }

    self.pos += buf.len() as u64;

    Ok(())
  }

  /// Reads the next `N` bytes.
  ///
  /// # Errors
  ///
  /// As [`Stream::read_exact`].
  pub fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
    let mut buf = [0; N];
    self.read_exact(&mut buf)?;

    Ok(buf)
  }

  /// Discards `n` bytes, counting them into the offset.
  ///
  /// # Arguments
  ///
  /// * `n` - How many bytes to discard.
  ///
  /// # Errors
  ///
  /// [`MatError::Truncated`] if fewer than `n` bytes are left (at the end of the input, past the bytes that were
  /// there), [`MatError::Corrupt`] if a compressed element does not inflate, and [`MatError::Io`] if reading fails.
  pub fn skip(&mut self, n: u64) -> Result<()> {
    let copied = io::copy(&mut (&mut self.src).take(n), &mut io::sink()).map_err(|e| self.io_error(e))?;
    self.pos += copied;

    if copied < n {
      return Err(self.io_error(io::ErrorKind::UnexpectedEof.into()));
    }

    Ok(())
  }

  /// Reads an 8-byte tag, normal or small (a small element's payload is returned inside the [`Tag`]).
  ///
  /// # Arguments
  ///
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of the enclosing element may
  ///   lie.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::ElementBeyondParent`] if the tag itself or a normal element's payload
  /// does not fit before `end`, or with [`Malformed::BadTag`] if a small element claims more than 4 bytes; else as
  /// [`Stream::read_exact`].
  pub fn read_tag(&mut self, end: u64) -> Result<Tag> {
    let remaining = end.saturating_sub(self.pos);

    if remaining < 8 {
      return Err(self.malformed(Malformed::ElementBeyondParent { len: 8, remaining }));
    }

    let bytes: [u8; 8] = self.read_array()?;
    let first = self.order.u32([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let second = [bytes[4], bytes[5], bytes[6], bytes[7]];
    // A small data element packs its length into the upper half of the first word and its payload into the second.
    let small_len = first >> 16;

    if small_len != 0 {
      let tag = Tag {
        dtype: first & 0xFFFF,
        len: small_len,
        small: Some(second),
      };

      if small_len > 4 {
        return Err(self.malformed(Malformed::BadTag {
          dtype: tag.dtype,
          len: tag.len,
        }));
      }

      return Ok(tag);
    }

    let len = self.order.u32(second);
    let remaining = end.saturating_sub(self.pos);

    if u64::from(len) > remaining {
      return Err(self.malformed(Malformed::ElementBeyondParent {
        len: u64::from(len),
        remaining,
      }));
    }

    Ok(Tag {
      dtype: first,
      len,
      small: None,
    })
  }

  /// Skips a normal element's padding to the next 8-byte boundary, never past `end`.
  ///
  /// A small element has no padding. A writer may end a parent without its last child's padding, so the padding is
  /// clamped to what is left before `end`.
  ///
  /// # Arguments
  ///
  /// * `tag` - The tag of the element whose payload was just read.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of the enclosing element may
  ///   lie.
  ///
  /// # Errors
  ///
  /// As [`Stream::skip`].
  pub fn finish(&mut self, tag: &Tag, end: u64) -> Result<()> {
    if tag.small.is_some() {
      return Ok(());
    }

    let pad = u64::from(tag.len.wrapping_neg() % 8);

    self.skip(pad.min(end.saturating_sub(self.pos)))
  }

  /// Reads a payload of exactly `n` values of `T`, converted to native byte order, then its padding.
  ///
  /// Payloads above [`WHOLE_ALLOCATION`] grow as their bytes arrive, so a forged length runs out of input before it
  /// runs out of memory.
  ///
  /// # Arguments
  ///
  /// * `tag` - The payload's tag, just read; its length must be `n * size_of::<T>()` bytes.
  /// * `n` - The number of values the payload must hold.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of the enclosing element may
  ///   lie.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::LengthMismatch`] if the payload is not exactly `n` values (`found` is
  /// its value count, or its byte length when that is not a whole number of values); else as [`Stream::skip`].
  pub fn read_values<T: Element>(&mut self, tag: &Tag, n: usize, end: u64) -> Result<Vec<T>> {
    let size = size_of::<T>();
    let len = tag.len as usize;

    if !len.is_multiple_of(size) || len / size != n {
      let found = if len.is_multiple_of(size) { len / size } else { len };

      return Err(self.malformed(Malformed::LengthMismatch {
        expected: n as u64,
        found: found as u64,
      }));
    }

    let mut values = if let Some(inline) = tag.small {
      let mut values = vec![T::zeroed(); n];
      bytemuck::cast_slice_mut(&mut values).copy_from_slice(&inline[..len]);

      values
    } else if len <= WHOLE_ALLOCATION {
      let mut values = vec![T::zeroed(); n];
      self.read_exact(bytemuck::cast_slice_mut(&mut values))?;

      values
    } else {
      let chunk = WHOLE_ALLOCATION / size;
      let mut values = Vec::new();

      while values.len() < n {
        let start = values.len();
        values.resize(start + chunk.min(n - start), T::zeroed());
        self.read_exact(bytemuck::cast_slice_mut(&mut values[start..]))?;
      }

      values
    };

    if self.order != ByteOrder::NATIVE && size > 1 {
      for value in &mut values {
        *value = value.swap();
      }
    }

    self.finish(tag, end)?;

    Ok(values)
  }

  /// Reads a payload of any length as bytes, then its padding.
  ///
  /// # Arguments
  ///
  /// * `tag` - The payload's tag, just read.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of the enclosing element may
  ///   lie.
  ///
  /// # Errors
  ///
  /// As [`Stream::skip`].
  pub fn read_bytes(&mut self, tag: &Tag, end: u64) -> Result<Vec<u8>> {
    self.read_values::<u8>(tag, tag.len as usize, end)
  }

  /// Reads a payload of any whole number of `T`, then its padding.
  ///
  /// # Arguments
  ///
  /// * `tag` - The payload's tag, just read.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of the enclosing element may
  ///   lie.
  ///
  /// # Errors
  ///
  /// As [`Stream::read_values`]: a byte length that is not a multiple of `size_of::<T>()` is
  /// [`Malformed::LengthMismatch`].
  pub fn read_all<T: Element>(&mut self, tag: &Tag, end: u64) -> Result<Vec<T>> {
    let n = tag.len as usize / size_of::<T>();
    self.read_values(tag, n, end)
  }

  /// Decodes a `u32` in the file's byte order.
  ///
  /// # Arguments
  ///
  /// * `bytes` - The four bytes as stored.
  pub fn u32(&self, bytes: [u8; 4]) -> u32 {
    self.order.u32(bytes)
  }
}
