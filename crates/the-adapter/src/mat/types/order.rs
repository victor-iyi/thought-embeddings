//! The byte order of a MAT file.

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
