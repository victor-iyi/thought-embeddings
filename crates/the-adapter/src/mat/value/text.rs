//! Char arrays: the UTF-16 code units MATLAB stores, and their text.

use crate::mat::types::{DataType, Dims};

/// A `char` array: MATLAB's UTF-16 code units, kept as read, plus the storage type they came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Char {
  /// Dimensions.
  pub dims: Dims,
  /// The storage type: `miUTF8`, `miUTF16`, `miUINT16`, `miUTF32`, or `miINT8`/`miUINT8` (Latin-1).
  pub storage: DataType,
  /// UTF-16 code units, column-major.
  pub units: Vec<u16>,
}

impl Char {
  /// A `1 x n` char array from text, stored as `miUTF8`.
  ///
  /// `n` counts UTF-16 code units, so `"\u{1F600}"` is `1 x 2`.
  ///
  /// # Arguments
  ///
  /// * `text` - The characters, encoded to UTF-16 code units (a length past `u32::MAX` units saturates the dims).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::Char;
  ///
  /// let char = Char::from_text("caf\u{e9}");
  /// assert_eq!(char.dims.as_slice(), &[1, 4]);
  /// assert_eq!(char.text(), "caf\u{e9}");
  /// assert_eq!(Char::from_text("\u{1F600}").dims.as_slice(), &[1, 2]);
  /// ```
  #[must_use]
  pub fn from_text(text: &str) -> Self {
    let units: Vec<u16> = text.encode_utf16().collect();
    let n = u32::try_from(units.len()).unwrap_or(u32::MAX);

    Self {
      dims: Dims::row(n),
      storage: DataType::Utf8,
      units,
    }
  }

  /// The code units decoded as text in storage (column-major) order; unpaired surrogates become U+FFFD.
  #[must_use]
  pub fn text(&self) -> String {
    String::from_utf16_lossy(&self.units)
  }

  /// Each row of a 2-D char matrix as text (a `1 x n` array has one row; a `0 x n` array none).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::{Char, DataType, Dims};
  ///
  /// // MATLAB's ['ab'; 'cd'] is stored column-major: a, c, b, d.
  /// let matrix = Char { dims: Dims::new(&[2, 2]), storage: DataType::Utf16, units: "acbd".encode_utf16().collect() };
  /// assert_eq!(matrix.rows(), ["ab", "cd"]);
  /// ```
  #[must_use]
  pub fn rows(&self) -> Vec<String> {
    let rows = self.dims.first().map_or(0, |&r| r as usize);

    if rows == 0 {
      return Vec::new();
    }

    let columns = self.units.len() / rows;

    (0..rows)
      .map(|r| {
        let row: Vec<u16> = (0..columns).map(|c| self.units[c * rows + r]).collect();
        String::from_utf16_lossy(&row)
      })
      .collect()
  }

  /// Whether any code unit is U+FFFD, the replacement character.
  #[must_use]
  pub fn has_replacement(&self) -> bool {
    self.units.contains(&0xFFFD)
  }
}

/// Appends UTF-16 code units, stored as little-endian byte pairs, to `out` as text.
///
/// This is how a MATLAB char's stored units become a string. A lone surrogate becomes U+FFFD, and a trailing odd
/// byte is ignored.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::decode_utf16_le;
///
/// let mut text = String::from("> ");
/// decode_utf16_le(&[0x68, 0, 0x69, 0, 0x00, 0xd8, 0x21, 0], &mut text);
/// assert_eq!(text, "> hi\u{fffd}!");
/// ```
pub fn decode_utf16_le(units: &[u8], out: &mut String) {
  out.extend(
    char::decode_utf16(units.as_chunks::<2>().0.iter().map(|&unit| u16::from_le_bytes(unit)))
      .map(|c| c.unwrap_or(char::REPLACEMENT_CHARACTER)),
  );
}
