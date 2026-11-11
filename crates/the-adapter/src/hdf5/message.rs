//! The object-header messages a MATLAB v7.3 file uses: dataspace, datatype, data layout, filter pipeline and
//! attribute.
//!
//! Each parser reads one message's body; anything well formed that it does not decode is a
//! [`Hdf5Error::Unsupported`], never a guess.

use super::error::{Hdf5Error, Result};
use super::io::{Cursor, to_usize};

/// The element type of a dataset or attribute, as far as this reader decodes it (little-endian only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dtype {
  /// A two's-complement or unsigned integer of `size` bytes.
  Int {
    /// Bytes per element: 1, 2, 4 or 8.
    size: usize,
    /// Whether it is signed.
    signed: bool,
  },
  /// An IEEE 754 binary float of `size` bytes (4 or 8).
  Float {
    /// Bytes per element.
    size: usize,
  },
  /// A fixed-length byte string.
  String {
    /// Bytes per element.
    size: usize,
  },
  /// An object reference: the address of an object header.
  Reference {
    /// Bytes per element (the file's address size).
    size: usize,
  },
  /// A variable-length sequence of `base` elements, its data in the global heap.
  VarLen {
    /// The element type of each sequence.
    base: Box<Dtype>,
  },
}

impl Dtype {
  /// Bytes one element takes in a dataset or attribute: for a variable-length type, its heap pointer.
  #[must_use]
  pub fn size(&self, offsets: u8) -> usize {
    match self {
      Self::Int { size, .. } | Self::Float { size } | Self::String { size } | Self::Reference { size } => *size,
      // A sequence length (4), a collection address and an object index (4).
      Self::VarLen { .. } => 8 + usize::from(offsets),
    }
  }
}

/// Datatype classes, as the message's first byte codes them.
mod class {
  /// Fixed-point (integer).
  pub const FIXED: u8 = 0;
  /// Floating-point.
  pub const FLOAT: u8 = 1;
  /// Fixed-length string.
  pub const STRING: u8 = 3;
  /// Reference.
  pub const REFERENCE: u8 = 7;
  /// Variable-length.
  pub const VARLEN: u8 = 9;
}

/// Parses a datatype message from `c`, leaving the cursor after it (a variable-length type nests its base).
pub(crate) fn dtype(c: &mut Cursor<'_>) -> Result<Dtype> {
  let at = c.offset();
  let head = c.u8()?;
  let bits = [c.u8()?, c.u8()?, c.u8()?];
  let size = to_usize(u64::from(c.u32()?));
  let (class, version) = (head & 0x0f, head >> 4);

  if !(1..=3).contains(&version) {
    return Err(Hdf5Error::unsupported(
      at,
      format!("datatype message version {version}"),
    ));
  }

  let big_endian = bits[0] & 1 != 0;

  Ok(match class {
    class::FIXED => {
      let (offset, precision) = (c.u16()?, c.u16()?);

      if big_endian || offset != 0 || usize::from(precision) != size * 8 || ![1, 2, 4, 8].contains(&size) {
        return Err(Hdf5Error::unsupported(
          at,
          format!("integer of {size} bytes, precision {precision}, offset {offset}, big-endian {big_endian}"),
        ));
      }

      Dtype::Int {
        size,
        signed: bits[0] & 0b1000 != 0,
      }
    }
    class::FLOAT => {
      let (offset, precision) = (c.u16()?, c.u16()?);
      let (_exp_at, exp_size, _mant_at, mant_size) = (c.u8()?, c.u8()?, c.u8()?, c.u8()?);
      let exponent_bias = c.u32()?;

      let ieee = matches!(
        (size, exp_size, mant_size, exponent_bias),
        (4, 8, 23, 127) | (8, 11, 52, 1023)
      );

      if big_endian || bits[0] & 0x40 != 0 || offset != 0 || usize::from(precision) != size * 8 || !ieee {
        return Err(Hdf5Error::unsupported(
          at,
          format!("float of {size} bytes that is not little-endian IEEE 754"),
        ));
      }

      Dtype::Float { size }
    }
    class::STRING => Dtype::String { size },
    class::REFERENCE => {
      if bits[0] & 0x0f != 0 {
        return Err(Hdf5Error::unsupported(at, "a region reference"));
      }

      Dtype::Reference { size }
    }
    class::VARLEN => Dtype::VarLen {
      base: Box::new(dtype(c)?),
    },
    other => return Err(Hdf5Error::unsupported(at, format!("datatype class {other}"))),
  })
}

// MATLAB writes two or three dimensions; four inline spare every object header an allocation, and HDF5's limit of 32
// still fits, on the heap.
/// The most dimensions a [`Shape`] holds without allocating.
const INLINE_RANK: usize = 4;

/// A list of dimension sizes or coordinates, slowest dimension first: up to four inline, more on the heap.
///
/// # Examples
///
/// ```
/// use the_adapter::hdf5::Shape;
///
/// let shape = Shape::from_slice(&[3, 105]);
/// assert_eq!(shape, [3, 105]);
/// assert_eq!(shape.iter().product::<u64>(), 315);
/// assert_eq!(Shape::from_slice(&[1, 2, 3, 4, 5]).len(), 5);
/// ```
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Shape(ShapeRepr);

// Invariant: a rank of at most INLINE_RANK is always inline, with zeros after it, so equal shapes compare equal.
/// How a [`Shape`] stores its dimensions.
#[derive(Clone, PartialEq, Eq, Hash)]
enum ShapeRepr {
  /// Up to [`INLINE_RANK`] dimensions.
  Inline {
    /// How many of `dims` are used.
    rank: u8,
    /// The dimensions, zero after `rank`.
    dims: [u64; INLINE_RANK],
  },
  /// More than [`INLINE_RANK`] dimensions.
  Heap(Box<[u64]>),
}

impl Shape {
  /// A shape of these dimensions.
  #[must_use]
  pub fn from_slice(dims: &[u64]) -> Self {
    if dims.len() > INLINE_RANK {
      return Self(ShapeRepr::Heap(dims.into()));
    }

    let mut inline = [0; INLINE_RANK];
    inline[..dims.len()].copy_from_slice(dims);

    #[expect(clippy::cast_possible_truncation, reason = "at most INLINE_RANK, checked above")]
    let rank = dims.len() as u8;

    Self(ShapeRepr::Inline { rank, dims: inline })
  }

  /// A shape of the `rank` values `next` yields, failing as soon as it fails.
  pub(crate) fn try_from_fn<E>(
    rank: usize,
    mut next: impl FnMut() -> std::result::Result<u64, E>,
  ) -> std::result::Result<Self, E> {
    if rank > INLINE_RANK {
      return (0..rank)
        .map(|_| next())
        .collect::<std::result::Result<Box<[u64]>, E>>()
        .map(|d| Self(ShapeRepr::Heap(d)));
    }

    let mut dims = [0; INLINE_RANK];

    for d in &mut dims[..rank] {
      *d = next()?;
    }

    #[expect(clippy::cast_possible_truncation, reason = "at most INLINE_RANK, checked above")]
    let rank = rank as u8;

    Ok(Self(ShapeRepr::Inline { rank, dims }))
  }
}

impl std::ops::Deref for Shape {
  type Target = [u64];

  fn deref(&self) -> &[u64] {
    match &self.0 {
      ShapeRepr::Inline { rank, dims } => &dims[..usize::from(*rank)],
      ShapeRepr::Heap(dims) => dims,
    }
  }
}

impl std::ops::DerefMut for Shape {
  fn deref_mut(&mut self) -> &mut [u64] {
    match &mut self.0 {
      ShapeRepr::Inline { rank, dims } => &mut dims[..usize::from(*rank)],
      ShapeRepr::Heap(dims) => dims,
    }
  }
}

impl std::fmt::Debug for Shape {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_list().entries(self.iter()).finish()
  }
}

impl<const N: usize> PartialEq<[u64; N]> for Shape {
  fn eq(&self, other: &[u64; N]) -> bool {
    **self == other[..]
  }
}

impl PartialEq<[u64]> for Shape {
  fn eq(&self, other: &[u64]) -> bool {
    **self == *other
  }
}

/// A dataspace: its shape, slowest dimension first, or a null space with no elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Space {
  /// Each dimension's size; empty for a scalar.
  pub shape: Shape,
  /// Whether it is a null dataspace (no elements at all).
  pub null: bool,
}

impl Space {
  /// Elements in the space, or `None` if the product overflows.
  #[must_use]
  pub fn numel(&self) -> Option<u64> {
    if self.null {
      return Some(0);
    }

    self.shape.iter().try_fold(1_u64, |n, &d| n.checked_mul(d))
  }
}

/// Parses a dataspace message (versions 1 and 2) with `lengths`-byte sizes.
pub(crate) fn space(c: &mut Cursor<'_>, lengths: u8) -> Result<Space> {
  let at = c.offset();
  let version = c.u8()?;
  let ndims = c.u8()?;
  let flags = c.u8()?;

  let null = match version {
    1 => {
      c.skip(5)?;
      false
    }
    2 => c.u8()? == 2,
    other => return Err(Hdf5Error::unsupported(at, format!("dataspace message version {other}"))),
  };

  let shape = Shape::try_from_fn(usize::from(ndims), || c.uint(lengths))?;

  if flags & 1 != 0 {
    for _ in 0..ndims {
      c.uint(lengths)?;
    }
  }

  Ok(Space { shape, null })
}

/// Where a dataset's raw data is stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Layout {
  /// In the object header itself.
  Compact {
    /// The bytes' absolute file offset (inside the header).
    at: u64,
    /// Their length.
    size: u64,
  },
  /// One run of bytes at `address` (relative), or nowhere if never written.
  Contiguous {
    /// The run's address, or `None` if it was never allocated.
    address: Option<u64>,
    /// Its size in bytes.
    size: u64,
  },
  /// Chunks indexed by a version 1 B-tree.
  Chunked {
    /// The B-tree's root node address (relative), or `None` if no chunk was written.
    btree: Option<u64>,
    /// Each chunk's shape, slowest dimension first (without the element-size entry).
    chunk: Shape,
    /// The element size the layout records, which must be the datatype's.
    element: u64,
  },
}

/// The undefined address: every byte 0xff.
pub(crate) fn defined(address: u64, offsets: u8) -> Option<u64> {
  let undefined = if offsets >= 8 {
    u64::MAX
  } else {
    (1_u64 << (8 * offsets)) - 1
  };

  (address != undefined).then_some(address)
}

/// Parses a data layout message (version 3, the one HDF5 1.8 writes by default).
pub(crate) fn layout(c: &mut Cursor<'_>, offsets: u8, lengths: u8) -> Result<Layout> {
  let at = c.offset();
  let version = c.u8()?;

  if version != 3 {
    return Err(Hdf5Error::unsupported(
      at,
      format!("data layout message version {version}"),
    ));
  }

  Ok(match c.u8()? {
    0 => {
      let size = usize::from(c.u16()?);
      let at = c.offset();
      c.skip(size)?;

      Layout::Compact { at, size: size as u64 }
    }
    1 => Layout::Contiguous {
      address: defined(c.uint(offsets)?, offsets),
      size: c.uint(lengths)?,
    },
    2 => {
      let rank = usize::from(c.u8()?);
      let btree = defined(c.uint(offsets)?, offsets);
      // The last entry is the element size, not a dimension.
      let chunk = Shape::try_from_fn(rank.saturating_sub(1), || c.u32().map(u64::from))?;
      let element = if rank > 0 { u64::from(c.u32()?) } else { 0 };

      Layout::Chunked { btree, chunk, element }
    }
    other => return Err(Hdf5Error::unsupported(at, format!("data layout class {other}"))),
  })
}

/// One filter of a dataset's pipeline, in the order they were applied when writing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
  /// zlib (filter 1).
  Deflate,
  /// Byte shuffle (filter 2) of elements of this many bytes.
  Shuffle(usize),
}

/// Parses a filter pipeline message (versions 1 and 2); refuses any filter but deflate and shuffle.
pub(crate) fn filters(c: &mut Cursor<'_>) -> Result<Vec<Filter>> {
  let at = c.offset();
  let version = c.u8()?;
  let count = c.u8()?;

  if version == 1 {
    c.skip(6)?;
  } else if version != 2 {
    return Err(Hdf5Error::unsupported(
      at,
      format!("filter pipeline message version {version}"),
    ));
  }

  let mut out = Vec::with_capacity(usize::from(count));

  for _ in 0..count {
    let id = c.u16()?;

    let name_len = if version == 1 || id >= 256 {
      usize::from(c.u16()?)
    } else {
      0
    };

    let _flags = c.u16()?;
    let values = usize::from(c.u16()?);

    let name_len = if version == 1 {
      name_len.div_ceil(8) * 8
    } else {
      name_len
    };

    c.skip(name_len)?;

    let first = if values > 0 { Some(c.u32()?) } else { None };
    c.skip(4 * values.saturating_sub(1))?;

    if version == 1 && values % 2 == 1 {
      c.skip(4)?;
    }

    out.push(match id {
      1 => Filter::Deflate,
      2 => Filter::Shuffle(first.map_or(1, |size| to_usize(u64::from(size)))),
      other => return Err(Hdf5Error::unsupported(at, format!("filter {other}"))),
    });
  }

  Ok(out)
}

// MATLAB's attribute names (`MATLAB_class`, `MATLAB_fields`) and most of their values (a class name, a flag, two heap
// pointers) fit in 22 bytes, so an attribute costs no allocation of its own.
/// The most bytes [`Bytes`] holds without allocating.
const INLINE_BYTES: usize = 22;

/// A short byte string held inline, or a longer one on the heap.
#[derive(Clone, PartialEq, Eq)]
enum Bytes {
  /// Up to [`INLINE_BYTES`] bytes.
  Inline {
    /// How many of `bytes` are used.
    len: u8,
    /// The bytes, zero after `len`.
    bytes: [u8; INLINE_BYTES],
  },
  /// More than [`INLINE_BYTES`] bytes.
  Heap(Box<[u8]>),
}

impl Bytes {
  /// A copy of `bytes`.
  fn new(bytes: &[u8]) -> Self {
    if bytes.len() > INLINE_BYTES {
      return Self::Heap(bytes.into());
    }

    let mut inline = [0; INLINE_BYTES];
    inline[..bytes.len()].copy_from_slice(bytes);

    #[expect(clippy::cast_possible_truncation, reason = "at most INLINE_BYTES, checked above")]
    let len = bytes.len() as u8;

    Self::Inline { len, bytes: inline }
  }

  /// The bytes.
  fn as_slice(&self) -> &[u8] {
    match self {
      Self::Inline { len, bytes } => &bytes[..usize::from(*len)],
      Self::Heap(bytes) => bytes,
    }
  }
}

impl std::fmt::Debug for Bytes {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    self.as_slice().fmt(f)
  }
}

/// An attribute: its name, type, shape and raw data (heap pointers for a variable-length type).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attribute {
  /// The attribute's name, as UTF-8 (invalid bytes replaced).
  name: Bytes,
  /// Its element type.
  pub dtype: Dtype,
  /// Its dataspace.
  pub space: Space,
  /// Its raw data, element after element.
  data: Bytes,
}

impl Attribute {
  /// An attribute of these parts.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::hdf5::{Attribute, Dtype, Shape, Space};
  ///
  /// let space = Space { shape: Shape::from_slice(&[]), null: false };
  /// let class = Attribute::new("MATLAB_class", Dtype::String { size: 6 }, space, b"double");
  /// assert_eq!((class.name(), class.text().as_deref()), ("MATLAB_class", Some("double")));
  /// ```
  #[must_use]
  pub fn new(name: &str, dtype: Dtype, space: Space, data: &[u8]) -> Self {
    Self {
      name: Bytes::new(name.as_bytes()),
      dtype,
      space,
      data: Bytes::new(data),
    }
  }

  /// The attribute's name.
  #[must_use]
  pub fn name(&self) -> &str {
    std::str::from_utf8(self.name.as_slice()).unwrap_or_default()
  }

  /// Its raw data, element after element.
  #[must_use]
  pub fn data(&self) -> &[u8] {
    self.data.as_slice()
  }

  /// The attribute as text: a fixed-length string with its trailing NULs and spaces removed.
  #[must_use]
  pub fn text(&self) -> Option<String> {
    self
      .text_bytes()
      .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
  }

  /// The bytes of [`Attribute::text`], unconverted: no allocation.
  #[must_use]
  pub fn text_bytes(&self) -> Option<&[u8]> {
    match self.dtype {
      Dtype::String { .. } => {
        let data = self.data();
        let end = data.iter().rposition(|&b| b != 0 && b != b' ').map_or(0, |i| i + 1);

        Some(&data[..end])
      }
      _ => None,
    }
  }

  /// The attribute's first element as an integer, if it is one.
  #[must_use]
  pub fn integer(&self) -> Option<i64> {
    let Dtype::Int { size, signed } = self.dtype else {
      return None;
    };

    let bytes = self.data().get(..size)?;
    let mut wide = [0; 8];
    wide[..size].copy_from_slice(bytes);

    let fill = if signed && bytes[size - 1] & 0x80 != 0 { 0xff } else { 0 };
    wide[size..].fill(fill);

    Some(i64::from_le_bytes(wide))
  }
}

/// Parses an attribute message (versions 1 to 3).
pub(crate) fn attribute(c: &mut Cursor<'_>, offsets: u8, lengths: u8) -> Result<Attribute> {
  let at = c.offset();
  let version = c.u8()?;
  c.skip(1)?;

  let name_len = usize::from(c.u16()?);
  let dtype_len = usize::from(c.u16()?);
  let space_len = usize::from(c.u16()?);
  let padded = |len: usize| if version == 1 { len.div_ceil(8) * 8 } else { len };

  match version {
    1 | 2 => {}
    3 => c.skip(1)?,
    other => return Err(Hdf5Error::unsupported(at, format!("attribute message version {other}"))),
  }

  let name_bytes = c.take(padded(name_len))?;

  let name_end = name_bytes
    .iter()
    .position(|&b| b == 0)
    .unwrap_or(name_bytes.len().min(name_len));

  let name = Bytes::new(String::from_utf8_lossy(&name_bytes[..name_end]).as_bytes());
  let dtype_at = c.offset();
  let dtype = dtype(&mut Cursor::new(c.take(padded(dtype_len))?, dtype_at))?;
  let space_at = c.offset();
  let space = space(&mut Cursor::new(c.take(padded(space_len))?, space_at), lengths)?;

  let numel = space
    .numel()
    .ok_or_else(|| Hdf5Error::malformed(at, "attribute dataspace overflows"))?;

  let len = to_usize(numel).saturating_mul(dtype.size(offsets));
  let data = Bytes::new(c.take(len)?);

  Ok(Attribute {
    name,
    dtype,
    space,
    data,
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_signed_integer_attribute_sign_extends_and_a_string_drops_its_padding() {
    let space = |shape: &[u64]| Space {
      shape: Shape::from_slice(shape),
      null: false,
    };

    let int = Attribute::new(
      "n",
      Dtype::Int { size: 2, signed: true },
      space(&[1]),
      &(-2_i16).to_le_bytes(),
    );

    let text = Attribute::new("s", Dtype::String { size: 8 }, space(&[]), b"double\0\0");

    let long = Attribute::new(
      "a_name_longer_than_twenty_two_bytes",
      Dtype::String { size: 40 },
      space(&[]),
      &[b'x'; 40],
    );

    assert_eq!(int.integer(), Some(-2));
    assert_eq!(text.text().as_deref(), Some("double"));
    assert_eq!(int.text(), None);
    assert_eq!(text.text_bytes(), Some(&b"double"[..]));

    assert_eq!(
      (long.name(), long.data().len()),
      ("a_name_longer_than_twenty_two_bytes", 40)
    );
  }

  #[test]
  fn only_the_all_ones_address_is_undefined() {
    assert_eq!(defined(u64::MAX, 8), None);
    assert_eq!(defined(0xffff_ffff, 4), None);
    assert_eq!(defined(96, 8), Some(96));
  }

  #[test]
  fn a_null_space_has_no_elements_and_a_scalar_one() {
    assert_eq!(
      Space {
        shape: Shape::from_slice(&[]),
        null: false
      }
      .numel(),
      Some(1)
    );

    assert_eq!(
      Space {
        shape: Shape::from_slice(&[3, 0]),
        null: false
      }
      .numel(),
      Some(0)
    );

    assert_eq!(
      Space {
        shape: Shape::from_slice(&[]),
        null: true
      }
      .numel(),
      Some(0)
    );

    assert_eq!(
      Space {
        shape: Shape::from_slice(&[u64::MAX, 2]),
        null: false
      }
      .numel(),
      None
    );
  }
}
