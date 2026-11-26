//! The type codes of data element tags: how a payload is stored.

use the_store::Closed;

use super::class::NumericClass;

/// The type code of a data element tag (`miINT8` .. `miUTF32`); codes 8, 10 and 11 are reserved by the format. A
/// name is the format's own, such as `miDOUBLE`.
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Closed)]
#[repr(u32)]
pub enum DataType {
  /// `miINT8`.
  #[closed(rename = "miINT8")]
  Int8 = 1,
  /// `miUINT8`.
  #[closed(rename = "miUINT8")]
  UInt8 = 2,
  /// `miINT16`.
  #[closed(rename = "miINT16")]
  Int16 = 3,
  /// `miUINT16`.
  #[closed(rename = "miUINT16")]
  UInt16 = 4,
  /// `miINT32`.
  #[closed(rename = "miINT32")]
  Int32 = 5,
  /// `miUINT32`.
  #[closed(rename = "miUINT32")]
  UInt32 = 6,
  /// `miSINGLE`.
  #[closed(rename = "miSINGLE")]
  Single = 7,
  /// `miDOUBLE`.
  #[closed(rename = "miDOUBLE")]
  Double = 9,
  /// `miINT64`.
  #[closed(rename = "miINT64")]
  Int64 = 12,
  /// `miUINT64`.
  #[closed(rename = "miUINT64")]
  UInt64 = 13,
  /// `miMATRIX`: an array with flags, dimensions, a name and a payload.
  #[closed(rename = "miMATRIX")]
  Matrix = 14,
  /// `miCOMPRESSED`: a zlib stream holding one more data element.
  #[closed(rename = "miCOMPRESSED")]
  Compressed = 15,
  /// `miUTF8`.
  #[closed(rename = "miUTF8")]
  Utf8 = 16,
  /// `miUTF16`.
  #[closed(rename = "miUTF16")]
  Utf16 = 17,
  /// `miUTF32`.
  #[closed(rename = "miUTF32")]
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
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_format_names_are_unchanged() {
    let codes = [1, 2, 3, 4, 5, 6, 7, 9, 12, 13, 14, 15, 16, 17, 18];
    let names = codes.map(|code| DataType::from_code(code).map_or("", DataType::name));

    assert_eq!(
      names,
      [
        "miINT8",
        "miUINT8",
        "miINT16",
        "miUINT16",
        "miINT32",
        "miUINT32",
        "miSINGLE",
        "miDOUBLE",
        "miINT64",
        "miUINT64",
        "miMATRIX",
        "miCOMPRESSED",
        "miUTF8",
        "miUTF16",
        "miUTF32",
      ]
    );

    assert_eq!(
      NumericClass::ALL.map(NumericClass::name),
      [
        "double", "single", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"
      ]
    );

    assert_eq!(
      NumericClass::ALL.map(NumericClass::code),
      [6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    );
  }
}
