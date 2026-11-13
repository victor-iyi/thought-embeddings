//! Array classes: the MATLAB class of an array, the ten numeric classes, and the flag bits beside them.

use std::fmt;

use super::data_type::DataType;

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
