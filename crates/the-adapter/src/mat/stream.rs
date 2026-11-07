//! A positioned reader over one top-level element's data: tags, padding, typed payloads and the current path.

use std::fmt::Write as _;
use std::io::{self, Read};

use super::error::{Location, Malformed, MatError, Result};
use super::types::{ByteOrder, DataType};

// Payloads up to this size are allocated whole; larger ones grow as bytes arrive, so a forged length in a tiny
// compressed element cannot make the reader allocate gigabytes before the input runs out.
const WHOLE_ALLOCATION: usize = 64 << 20;

/// A data element tag.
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
  /// Element `index` of a struct array; `single` arrays print no index.
  Element { index: usize, single: bool },
  /// Field `index` of the struct whose names are at `level` of the names stack.
  Field { level: usize, index: usize },
  /// Element `index` of a cell array.
  Cell(usize),
}

/// A value type that can be read straight from payload bytes.
pub(crate) trait Element: bytemuck::Pod {
  /// Reverses the byte order.
  #[must_use]
  fn swap(self) -> Self;
}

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
pub(crate) struct Stream<S> {
  src: S,
  /// Bytes consumed from `src`.
  pos: u64,
  order: ByteOrder,
  /// File offset of the top-level element's tag.
  element: u64,
  compressed: bool,
  /// The top-level variable's name, the root of every path.
  pub name: String,
  pub path: Vec<Segment>,
  /// Field names of the structs being read, outermost first; `Segment::Field` points into it.
  pub names: Vec<Vec<String>>,
}

impl<S: Read> Stream<S> {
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

  /// Bytes consumed so far.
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

  pub fn malformed(&self, kind: Malformed) -> MatError {
    MatError::Malformed {
      kind,
      at: Box::new(self.location()),
    }
  }

  pub fn io_error(&self, error: io::Error) -> MatError {
    MatError::from_io(error, self.location())
  }

  pub fn read_exact(&mut self, buf: &mut [u8]) -> Result<()> {
    if let Err(error) = self.src.read_exact(buf) {
      return Err(self.io_error(error));
    }

    self.pos += buf.len() as u64;
    Ok(())
  }

  pub fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
    let mut buf = [0; N];
    self.read_exact(&mut buf)?;
    Ok(buf)
  }

  /// Discards `n` bytes.
  pub fn skip(&mut self, n: u64) -> Result<()> {
    let copied = io::copy(&mut (&mut self.src).take(n), &mut io::sink()).map_err(|e| self.io_error(e))?;
    self.pos += copied;
    if copied < n {
      return Err(self.io_error(io::ErrorKind::UnexpectedEof.into()));
    }

    Ok(())
  }

  /// Reads a tag; a normal element's payload and padding must fit before `end`.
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
  pub fn finish(&mut self, tag: &Tag, end: u64) -> Result<()> {
    if tag.small.is_some() {
      return Ok(());
    }

    let pad = u64::from(tag.len.wrapping_neg() % 8);
    self.skip(pad.min(end.saturating_sub(self.pos)))
  }

  /// Reads a payload of exactly `n` values of `T`, then its padding.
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
  pub fn read_bytes(&mut self, tag: &Tag, end: u64) -> Result<Vec<u8>> {
    self.read_values::<u8>(tag, tag.len as usize, end)
  }

  /// Reads a payload of any whole number of `T`, then its padding.
  pub fn read_all<T: Element>(&mut self, tag: &Tag, end: u64) -> Result<Vec<T>> {
    let n = tag.len as usize / size_of::<T>();
    self.read_values(tag, n, end)
  }

  /// Decodes a `u32` in the file's byte order.
  pub fn u32(&self, bytes: [u8; 4]) -> u32 {
    self.order.u32(bytes)
  }
}
