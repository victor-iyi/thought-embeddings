//! The MAT v5 vocabulary: byte order, data types, array classes, flags and dimensions.
//!
//! Each type converts to and from its code in the file ([`DataType::from_code`], [`ArrayClass::from_code`],
//! [`ArrayFlags::from_byte`]) and names itself as the format or MATLAB does.
//!
//! # Examples
//!
//! ```
//! use the_adapter::mat::{ArrayClass, DataType, Dims, NumericClass};
//!
//! assert_eq!(DataType::from_code(9), Some(DataType::Double));
//! assert_eq!(ArrayClass::from_code(6), Some(ArrayClass::Numeric(NumericClass::Double)));
//! assert_eq!(Dims::new(&[2, 3]).to_string(), "2x3");
//! ```

use std::fmt;

/// Byte order of a MAT file, from the endian indicator in its header.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::ByteOrder;
///
/// assert_eq!(ByteOrder::Big.u32([0, 0, 1, 0]), 256);
/// assert_eq!(ByteOrder::Little.u32(ByteOrder::Little.u32_bytes(7)), 7);
/// assert_eq!(ByteOrder::Big.u16([1, 2]), 0x0102);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ByteOrder {
  /// Indicator `IM`.
  Little,
  /// Indicator `MI`.
  Big,
}

impl ByteOrder {
  /// The byte order of the machine running this code.
  pub const NATIVE: Self = if cfg!(target_endian = "big") {
    Self::Big
  } else {
    Self::Little
  };

  /// Decodes the `u16` in `bytes`, which are in this order.
  #[must_use]
  pub const fn u16(self, bytes: [u8; 2]) -> u16 {
    match self {
      Self::Little => u16::from_le_bytes(bytes),
      Self::Big => u16::from_be_bytes(bytes),
    }
  }

  /// Decodes the `u32` in `bytes`, which are in this order.
  #[must_use]
  pub const fn u32(self, bytes: [u8; 4]) -> u32 {
    match self {
      Self::Little => u32::from_le_bytes(bytes),
      Self::Big => u32::from_be_bytes(bytes),
    }
  }

  /// Encodes `value` as 4 bytes in this order.
  #[must_use]
  pub const fn u32_bytes(self, value: u32) -> [u8; 4] {
    match self {
      Self::Little => value.to_le_bytes(),
      Self::Big => value.to_be_bytes(),
    }
  }
}

/// The type code of a data element tag (`miINT8` .. `miUTF32`); codes 8, 10 and 11 are reserved by the format.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::{DataType, NumericClass};
///
/// let double = DataType::from_code(9).expect("9 is miDOUBLE");
/// assert_eq!((double.name(), double.size(), double.code()), ("miDOUBLE", Some(8), 9));
/// assert_eq!(double.numeric_class(), Some(NumericClass::Double));
/// assert_eq!(DataType::from_code(8), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum DataType {
  /// `miINT8`.
  Int8 = 1,
  /// `miUINT8`.
  UInt8 = 2,
  /// `miINT16`.
  Int16 = 3,
  /// `miUINT16`.
  UInt16 = 4,
  /// `miINT32`.
  Int32 = 5,
  /// `miUINT32`.
  UInt32 = 6,
  /// `miSINGLE`.
  Single = 7,
  /// `miDOUBLE`.
  Double = 9,
  /// `miINT64`.
  Int64 = 12,
  /// `miUINT64`.
  UInt64 = 13,
  /// `miMATRIX`: an array with flags, dimensions, a name and a payload.
  Matrix = 14,
  /// `miCOMPRESSED`: a zlib stream holding one more data element.
  Compressed = 15,
  /// `miUTF8`.
  Utf8 = 16,
  /// `miUTF16`.
  Utf16 = 17,
  /// `miUTF32`.
  Utf32 = 18,
}

impl DataType {
  /// The data type with tag code `code`, or `None` for a reserved or unknown code.
  #[must_use]
  pub const fn from_code(code: u32) -> Option<Self> {
    Some(match code {
      1 => Self::Int8,
      2 => Self::UInt8,
      3 => Self::Int16,
      4 => Self::UInt16,
      5 => Self::Int32,
      6 => Self::UInt32,
      7 => Self::Single,
      9 => Self::Double,
      12 => Self::Int64,
      13 => Self::UInt64,
      14 => Self::Matrix,
      15 => Self::Compressed,
      16 => Self::Utf8,
      17 => Self::Utf16,
      18 => Self::Utf32,
      _ => return None,
    })
  }

  /// The tag code.
  #[must_use]
  pub const fn code(self) -> u32 {
    self as u32
  }

  /// Bytes per value, or `None` for `miMATRIX` and `miCOMPRESSED`.
  #[must_use]
  pub const fn size(self) -> Option<usize> {
    match self {
      Self::Int8 | Self::UInt8 | Self::Utf8 => Some(1),
      Self::Int16 | Self::UInt16 | Self::Utf16 => Some(2),
      Self::Int32 | Self::UInt32 | Self::Single | Self::Utf32 => Some(4),
      Self::Double | Self::Int64 | Self::UInt64 => Some(8),
      Self::Matrix | Self::Compressed => None,
    }
  }

  /// The numeric class with the same value type, for the ten numeric storage types.
  #[must_use]
  pub const fn numeric_class(self) -> Option<NumericClass> {
    Some(match self {
      Self::Double => NumericClass::Double,
      Self::Single => NumericClass::Single,
      Self::Int8 => NumericClass::Int8,
      Self::UInt8 => NumericClass::UInt8,
      Self::Int16 => NumericClass::Int16,
      Self::UInt16 => NumericClass::UInt16,
      Self::Int32 => NumericClass::Int32,
      Self::UInt32 => NumericClass::UInt32,
      Self::Int64 => NumericClass::Int64,
      Self::UInt64 => NumericClass::UInt64,
      Self::Matrix | Self::Compressed | Self::Utf8 | Self::Utf16 | Self::Utf32 => return None,
    })
  }

  /// The format's own name, such as `miDOUBLE`.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Int8 => "miINT8",
      Self::UInt8 => "miUINT8",
      Self::Int16 => "miINT16",
      Self::UInt16 => "miUINT16",
      Self::Int32 => "miINT32",
      Self::UInt32 => "miUINT32",
      Self::Single => "miSINGLE",
      Self::Double => "miDOUBLE",
      Self::Int64 => "miINT64",
      Self::UInt64 => "miUINT64",
      Self::Matrix => "miMATRIX",
      Self::Compressed => "miCOMPRESSED",
      Self::Utf8 => "miUTF8",
      Self::Utf16 => "miUTF16",
      Self::Utf32 => "miUTF32",
    }
  }
}

impl fmt::Display for DataType {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.name())
  }
}

/// The MATLAB class of an array (`mxCELL_CLASS` .. `mxOPAQUE_CLASS`).
///
/// # Examples
///
/// ```
/// use the_adapter::mat::{ArrayClass, NumericClass};
///
/// let class = ArrayClass::Numeric(NumericClass::Single);
/// assert_eq!(ArrayClass::from_code(class.code()), Some(class));
/// assert_eq!(class.to_string(), "single");
/// assert_eq!(ArrayClass::Function.name(), "function_handle");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ArrayClass {
  /// `cell`.
  Cell,
  /// `struct`.
  Struct,
  /// A MATLAB object (unsupported).
  Object,
  /// `char`.
  Char,
  /// A sparse matrix (unsupported).
  Sparse,
  /// A numeric class (`mxDOUBLE_CLASS` .. `mxUINT64_CLASS`, codes 6 to 15).
  Numeric(NumericClass),
  /// A function handle (unsupported).
  Function,
  /// An opaque object, such as a `string` or `table` (unsupported).
  Opaque,
}

impl ArrayClass {
  /// The class with class code `code` (the low byte of the array-flags word), or `None` for an unknown code.
  #[must_use]
  pub const fn from_code(code: u8) -> Option<Self> {
    Some(match code {
      1 => Self::Cell,
      2 => Self::Struct,
      3 => Self::Object,
      4 => Self::Char,
      5 => Self::Sparse,
      16 => Self::Function,
      17 => Self::Opaque,
      _ => match NumericClass::from_code(code) {
        Some(class) => Self::Numeric(class),
        None => return None,
      },
    })
  }

  /// The class code.
  #[must_use]
  pub const fn code(self) -> u8 {
    match self {
      Self::Cell => 1,
      Self::Struct => 2,
      Self::Object => 3,
      Self::Char => 4,
      Self::Sparse => 5,
      Self::Numeric(class) => class.code(),
      Self::Function => 16,
      Self::Opaque => 17,
    }
  }

  /// MATLAB's name for the class, such as `double` or `struct`.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Cell => "cell",
      Self::Struct => "struct",
      Self::Object => "object",
      Self::Char => "char",
      Self::Sparse => "sparse",
      Self::Numeric(class) => class.name(),
      Self::Function => "function_handle",
      Self::Opaque => "opaque",
    }
  }
}

impl fmt::Display for ArrayClass {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.name())
  }
}

/// The ten numeric MATLAB classes.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::{DataType, NumericClass};
///
/// for class in NumericClass::ALL {
///   assert_eq!(NumericClass::from_code(class.code()), Some(class));
///   assert_eq!(class.data_type().numeric_class(), Some(class));
/// }
/// assert_eq!(NumericClass::Int16.data_type(), DataType::Int16);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NumericClass {
  /// `double`.
  Double,
  /// `single`.
  Single,
  /// `int8`.
  Int8,
  /// `uint8`.
  UInt8,
  /// `int16`.
  Int16,
  /// `uint16`.
  UInt16,
  /// `int32`.
  Int32,
  /// `uint32`.
  UInt32,
  /// `int64`.
  Int64,
  /// `uint64`.
  UInt64,
}

impl NumericClass {
  /// Every numeric class, in class-code order.
  pub const ALL: [Self; 10] = [
    Self::Double,
    Self::Single,
    Self::Int8,
    Self::UInt8,
    Self::Int16,
    Self::UInt16,
    Self::Int32,
    Self::UInt32,
    Self::Int64,
    Self::UInt64,
  ];

  /// The numeric class with class code `code`, or `None` if `code` is not one of the ten numeric codes (6 to 15).
  #[must_use]
  pub const fn from_code(code: u8) -> Option<Self> {
    Some(match code {
      6 => Self::Double,
      7 => Self::Single,
      8 => Self::Int8,
      9 => Self::UInt8,
      10 => Self::Int16,
      11 => Self::UInt16,
      12 => Self::Int32,
      13 => Self::UInt32,
      14 => Self::Int64,
      15 => Self::UInt64,
      _ => return None,
    })
  }

  /// The class code.
  #[must_use]
  pub const fn code(self) -> u8 {
    match self {
      Self::Double => 6,
      Self::Single => 7,
      Self::Int8 => 8,
      Self::UInt8 => 9,
      Self::Int16 => 10,
      Self::UInt16 => 11,
      Self::Int32 => 12,
      Self::UInt32 => 13,
      Self::Int64 => 14,
      Self::UInt64 => 15,
    }
  }

  /// The storage type that holds this class without conversion.
  #[must_use]
  pub const fn data_type(self) -> DataType {
    match self {
      Self::Double => DataType::Double,
      Self::Single => DataType::Single,
      Self::Int8 => DataType::Int8,
      Self::UInt8 => DataType::UInt8,
      Self::Int16 => DataType::Int16,
      Self::UInt16 => DataType::UInt16,
      Self::Int32 => DataType::Int32,
      Self::UInt32 => DataType::UInt32,
      Self::Int64 => DataType::Int64,
      Self::UInt64 => DataType::UInt64,
    }
  }

  /// MATLAB's name for the class.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::Double => "double",
      Self::Single => "single",
      Self::Int8 => "int8",
      Self::UInt8 => "uint8",
      Self::Int16 => "int16",
      Self::UInt16 => "uint16",
      Self::Int32 => "int32",
      Self::UInt32 => "uint32",
      Self::Int64 => "int64",
      Self::UInt64 => "uint64",
    }
  }
}

impl fmt::Display for NumericClass {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str(self.name())
  }
}

/// The flag bits of an array-flags subelement.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::ArrayFlags;
///
/// let flags = ArrayFlags::from_byte(0x0A);
/// assert!(flags.complex && flags.logical && !flags.global);
/// assert_eq!(flags.to_byte(), 0x0A);
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ArrayFlags {
  /// The array has an imaginary part.
  pub complex: bool,
  /// The variable was declared `global`.
  pub global: bool,
  /// The array is `logical`.
  pub logical: bool,
}

impl ArrayFlags {
  /// The bit of the flag byte that marks a complex array.
  const COMPLEX: u8 = 0x08;
  /// The bit of the flag byte that marks a `global` variable.
  const GLOBAL: u8 = 0x04;
  /// The bit of the flag byte that marks a `logical` array.
  const LOGICAL: u8 = 0x02;

  /// Decodes the flag byte (bits 8..16 of the first flags word); other bits are ignored.
  #[must_use]
  pub const fn from_byte(byte: u8) -> Self {
    Self {
      complex: byte & Self::COMPLEX != 0,
      global: byte & Self::GLOBAL != 0,
      logical: byte & Self::LOGICAL != 0,
    }
  }

  /// Encodes the flag byte; [`ArrayFlags::from_byte`] decodes it back to `self`.
  #[must_use]
  pub const fn to_byte(self) -> u8 {
    (if self.complex { Self::COMPLEX } else { 0 })
      | (if self.global { Self::GLOBAL } else { 0 })
      | (if self.logical { Self::LOGICAL } else { 0 })
  }
}

// Almost every MATLAB array has two or three dimensions; keeping up to four inline spares an allocation per value.
/// The most dimensions [`Dims`] holds without a heap allocation.
const INLINE_DIMS: usize = 4;

/// The dimensions of an array, in MATLAB order (rows first).
///
/// Dereferences to `[u32]`; displays as `2x3`.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::Dims;
///
/// let dims = Dims::new(&[2, 3, 4, 5, 6]);
/// assert_eq!(dims.len(), 5);
/// assert_eq!(dims.numel(), 720);
/// assert_eq!(Dims::row(3), Dims::from([1, 3]));
/// assert_eq!(Dims::new(&[u32::MAX; 3]).checked_numel(), None);
/// ```
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Dims(DimsRepr);

/// How [`Dims`] stores its values.
// Equality and hashing are derived: `Dims::new` picks the variant from the length alone and zero-fills unused inline
// slots, so equal dimensions always have equal representations.
#[derive(Clone, PartialEq, Eq, Hash)]
enum DimsRepr {
  /// Up to [`INLINE_DIMS`] dimensions, stored in place.
  Inline {
    /// How many of `dims` are used.
    len: u8,
    /// The dimensions, zero after `len`.
    dims: [u32; INLINE_DIMS],
  },
  /// More than [`INLINE_DIMS`] dimensions.
  Heap(Box<[u32]>),
}

impl Dims {
  /// Dimensions from a slice, rows first.
  ///
  /// # Arguments
  ///
  /// * `dims` - Each dimension's length, rows first; up to the inline limit they are stored without allocating.
  #[must_use]
  pub fn new(dims: &[u32]) -> Self {
    if dims.len() <= INLINE_DIMS {
      let mut inline = [0; INLINE_DIMS];
      inline[..dims.len()].copy_from_slice(dims);

      #[expect(clippy::cast_possible_truncation, reason = "bounded by INLINE_DIMS above")]
      let len = dims.len() as u8;

      Self(DimsRepr::Inline { len, dims: inline })
    } else {
      Self(DimsRepr::Heap(dims.into()))
    }
  }

  /// A row vector of `n` elements: `1 x n`.
  #[must_use]
  pub fn row(n: u32) -> Self {
    Self::new(&[1, n])
  }

  /// The dimensions as a slice.
  #[must_use]
  pub fn as_slice(&self) -> &[u32] {
    match &self.0 {
      DimsRepr::Inline { len, dims } => &dims[..usize::from(*len)],
      DimsRepr::Heap(dims) => dims,
    }
  }

  /// The number of elements (the product of the dimensions; 1 for no dimensions), or `None` if it overflows `usize`.
  #[must_use]
  pub fn checked_numel(&self) -> Option<usize> {
    self
      .as_slice()
      .iter()
      .try_fold(1_usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
  }

  /// The number of elements, saturating at `usize::MAX` (the reader rejects dims whose product overflows).
  #[must_use]
  pub fn numel(&self) -> usize {
    self.checked_numel().unwrap_or(usize::MAX)
  }
}

impl std::ops::Deref for Dims {
  type Target = [u32];

  fn deref(&self) -> &[u32] {
    self.as_slice()
  }
}

impl fmt::Debug for Dims {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(self, f)
  }
}

impl fmt::Display for Dims {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for (i, d) in self.as_slice().iter().enumerate() {
      if i > 0 {
        f.write_str("x")?;
      }

      write!(f, "{d}")?;
    }

    Ok(())
  }
}

impl From<&[u32]> for Dims {
  fn from(dims: &[u32]) -> Self {
    Self::new(dims)
  }
}

impl<const N: usize> From<[u32; N]> for Dims {
  fn from(dims: [u32; N]) -> Self {
    Self::new(&dims)
  }
}
