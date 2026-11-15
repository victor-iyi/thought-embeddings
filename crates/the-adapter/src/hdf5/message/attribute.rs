//! The attribute message: a small named value kept in an object's header.

use super::dtype::{Dtype, dtype};
use super::space::{Space, space};
use crate::hdf5::error::{Hdf5Error, Result};
use crate::hdf5::io::{Cursor, to_usize};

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
///
/// # Examples
///
/// The attributes MATLAB puts on a `double` matrix, read from a file:
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::hdf5::{Dtype, Hdf5File};
/// use the_adapter::mat::{Data, Numeric, Value};
/// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
///
/// let value = Value::Numeric(Numeric::new([1, 2], Data::F64(vec![1.0, 2.0])));
/// let mut file = Hdf5File::open(Cursor::new(write_mat73(&[("v", &value)], WriteOptions::default())?))?;
/// let root = file.object(file.root())?;
/// let v = file.child(root.as_group().expect("the root is a group"), "v")?.expect("the file holds it");
/// let v = file.object(v)?;
///
/// let class = v.attribute("MATLAB_class").expect("every MATLAB value has a class");
/// assert_eq!(class.name(), "MATLAB_class");
/// assert_eq!(class.dtype, Dtype::String { size: 6 });
/// assert_eq!(class.data(), b"double");
/// assert_eq!(class.text().as_deref(), Some("double"));
/// assert_eq!(class.integer(), None, "a string is no integer");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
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
  /// The absolute file offset its message was read at, for errors; 0 for one built with [`Attribute::new`].
  at: u64,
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
      at: 0,
    }
  }

  /// The absolute file offset the attribute's message was read at.
  pub(crate) fn at(&self) -> u64 {
    self.at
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

  /// The attribute's first element as an integer, if it is one of 1 to 8 bytes.
  ///
  /// A signed integer is sign-extended. An unsigned 8-byte value above [`i64::MAX`] wraps to a negative number.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::hdf5::{Attribute, Dtype, Shape, Space};
  ///
  /// let scalar = || Space { shape: Shape::from_slice(&[]), null: false };
  /// let int32 = Dtype::Int { size: 4, signed: true };
  /// let decode = Attribute::new("MATLAB_int_decode", int32, scalar(), &(-2_i32).to_le_bytes());
  /// assert_eq!(decode.integer(), Some(-2));
  ///
  /// // No integer has 16 bytes, and one needs all of its bytes: neither is read as a number.
  /// let wide = Attribute::new("wide", Dtype::Int { size: 16, signed: false }, scalar(), &[1; 16]);
  /// let cut = Attribute::new("cut", Dtype::Int { size: 4, signed: false }, scalar(), &[1; 3]);
  /// assert_eq!((wide.integer(), cut.integer()), (None, None));
  /// ```
  #[must_use]
  pub fn integer(&self) -> Option<i64> {
    let Dtype::Int { size, signed } = self.dtype else {
      return None;
    };

    // The parser yields sizes 1, 2, 4 and 8 only; an attribute built by hand may claim any.
    if !(1..=8).contains(&size) {
      return None;
    }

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
    at,
  })
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::hdf5::message::Shape;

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
  fn an_integer_of_no_real_size_is_no_integer_and_never_a_panic() {
    let scalar = || Space {
      shape: Shape::from_slice(&[]),
      null: false,
    };

    // The public constructor takes any size; only 1 to 8 bytes can be an `i64`.
    for size in [0, 9, 16, usize::MAX] {
      for signed in [false, true] {
        let odd = Attribute::new("odd", Dtype::Int { size, signed }, scalar(), &[0xff; 16]);

        assert_eq!(odd.integer(), None, "{size} bytes, signed {signed}");
      }
    }

    // Every size in between is read, sign-extended when signed, and needs all of its bytes.
    for size in 1..=8 {
      let ones = Attribute::new("ones", Dtype::Int { size, signed: true }, scalar(), &[0xff; 8]);
      let unsigned = Attribute::new("ones", Dtype::Int { size, signed: false }, scalar(), &[0xff; 8]);

      let cut = Attribute::new(
        "cut",
        Dtype::Int { size, signed: true },
        scalar(),
        &[0xff; 8][..size - 1],
      );

      assert_eq!(ones.integer(), Some(-1), "{size} bytes");
      assert_eq!(cut.integer(), None, "{size} bytes, one missing");

      if size < 8 {
        assert_eq!(unsigned.integer(), Some((1_i64 << (8 * size)) - 1), "{size} bytes");
      }
    }
  }
}
