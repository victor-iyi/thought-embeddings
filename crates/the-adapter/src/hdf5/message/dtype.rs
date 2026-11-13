//! The datatype message: the element type of a dataset or an attribute.

use crate::hdf5::error::{Hdf5Error, Result};
use crate::hdf5::io::{Cursor, to_usize};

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
  ///
  /// # Arguments
  ///
  /// * `offsets` - Bytes per address in the file ([`Hdf5File::address_size`]), which a heap pointer holds one of.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::hdf5::Dtype;
  ///
  /// assert_eq!(Dtype::Float { size: 8 }.size(8), 8);
  ///
  /// // A variable-length string is a pointer into the global heap: a length, an address and an index.
  /// let names = Dtype::VarLen { base: Box::new(Dtype::String { size: 1 }) };
  /// assert_eq!(names.size(8), 16);
  /// ```
  ///
  /// [`Hdf5File::address_size`]: crate::hdf5::Hdf5File::address_size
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
