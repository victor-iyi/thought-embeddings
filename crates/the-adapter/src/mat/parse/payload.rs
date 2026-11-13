//! The payloads of a matrix: a struct's field names, numeric parts and char data.

use std::io::Read;

use crate::mat::error::{Malformed, MatError, Result};
use crate::mat::stream::{Stream, Tag};
use crate::mat::types::{DataType, Dims, NumericClass};
use crate::mat::value::{Char, Data};

impl<S: Read> Stream<S> {
  /// Reads a struct's field-name length and field names (NUL-padded to that length), in file order.
  ///
  /// # Arguments
  ///
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::UnexpectedType`] if the length is not one `miINT32` or the names are
  /// not `miINT8`/`miUINT8`, and [`Malformed::BadFieldNames`] for a negative or zero width with names, a byte count
  /// that is not a multiple of the width, or a name that is not UTF-8; else as [`Stream::read_values`].
  pub fn read_field_names(&mut self, end: u64) -> Result<Vec<String>> {
    let tag = self.read_tag(end)?;

    if tag.dtype != DataType::Int32.code() || tag.len != 4 {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "miINT32 field-name length",
        found: tag.dtype,
      }));
    }

    let width = match tag.small {
      Some(inline) => inline,
      None => self.read_array::<4>()?,
    };

    self.finish(&tag, end)?;

    let width = usize::try_from(self.u32(width).cast_signed())
      .map_err(|_| self.malformed(Malformed::BadFieldNames("negative length")))?;

    let tag = self.read_tag(end)?;

    if tag.dtype != DataType::Int8.code() && tag.dtype != DataType::UInt8.code() {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "miINT8 field names",
        found: tag.dtype,
      }));
    }

    // The block is only cut into names, so it passes through the stream's reusable buffer.
    let bytes = self.read_scratch(&tag, end)?;
    let names = self.split_field_names(&bytes, width);
    self.keep_scratch(bytes);

    names
  }

  /// Cuts a field-name block into its names: `width` bytes each, NUL-padded.
  ///
  /// # Arguments
  ///
  /// * `bytes` - The field-name block's payload.
  /// * `width` - The bytes each name occupies, from the field-name length subelement.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::BadFieldNames`] for a zero width with names, a byte count that is not
  /// a multiple of the width, or a name that is not UTF-8.
  fn split_field_names(&self, bytes: &[u8], width: usize) -> Result<Vec<String>> {
    if width == 0 {
      return if bytes.is_empty() {
        Ok(Vec::new())
      } else {
        Err(self.malformed(Malformed::BadFieldNames("zero width")))
      };
    }

    if !bytes.len().is_multiple_of(width) {
      return Err(self.malformed(Malformed::BadFieldNames("length is not a multiple of the width")));
    }

    bytes
      .chunks_exact(width)
      .map(|chunk| {
        let len = chunk.iter().position(|&b| b == 0).unwrap_or(chunk.len());

        match std::str::from_utf8(&chunk[..len]) {
          Ok(name) => Ok(name.to_owned()),
          Err(_) => Err(self.malformed(Malformed::BadFieldNames("not UTF-8"))),
        }
      })
      .collect()
  }

  /// Reads one numeric part (real or imaginary) of `n` values in its storage type; returns that type and the values.
  ///
  /// # Arguments
  ///
  /// * `n` - The number of values the dimensions promise.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::UnexpectedType`] if the storage type is not numeric; else as
  /// [`Stream::read_values`].
  pub(super) fn read_part(&mut self, n: usize, end: u64) -> Result<(DataType, Data)> {
    let tag = self.read_tag(end)?;

    let data = match tag.data_type() {
      Some(DataType::Double) => Data::F64(self.read_values(&tag, n, end)?),
      Some(DataType::Single) => Data::F32(self.read_values(&tag, n, end)?),
      Some(DataType::Int8) => Data::I8(self.read_values(&tag, n, end)?),
      Some(DataType::UInt8) => Data::U8(self.read_values(&tag, n, end)?),
      Some(DataType::Int16) => Data::I16(self.read_values(&tag, n, end)?),
      Some(DataType::UInt16) => Data::U16(self.read_values(&tag, n, end)?),
      Some(DataType::Int32) => Data::I32(self.read_values(&tag, n, end)?),
      Some(DataType::UInt32) => Data::U32(self.read_values(&tag, n, end)?),
      Some(DataType::Int64) => Data::I64(self.read_values(&tag, n, end)?),
      Some(DataType::UInt64) => Data::U64(self.read_values(&tag, n, end)?),
      _ => {
        return Err(self.malformed(Malformed::UnexpectedType {
          expected: "a numeric storage type",
          found: tag.dtype,
        }));
      }
    };

    let storage = data.class().data_type();

    Ok((storage, data))
  }

  /// Converts `data`, read as `storage`, to the array's `class` (see [`Data::into_class`]).
  ///
  /// # Arguments
  ///
  /// * `class` - The array's class, from its flags.
  /// * `storage` - The type `data` was stored as, for the error.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::LossyStorage`] if any value has no exact equal in `class`.
  pub(super) fn to_class(&self, data: Data, class: NumericClass, storage: DataType) -> Result<Data> {
    data
      .into_class(class)
      .ok_or_else(|| self.malformed(Malformed::LossyStorage { class, storage }))
  }

  /// Reads a char payload of `n` UTF-16 code units, stored in any of the char storage types.
  ///
  /// # Arguments
  ///
  /// * `dims` - The array's dimensions, kept in the result.
  /// * `n` - Their product: the number of code units the payload must decode to.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::UnexpectedType`] for a storage type no char can have,
  /// [`Malformed::BadText`] for text invalid in its encoding, and [`Malformed::LengthMismatch`] if it does not decode
  /// to exactly `n` code units; else as [`Stream::read_values`].
  pub(super) fn read_char(&mut self, dims: Dims, n: usize, end: u64) -> Result<Char> {
    let tag = self.read_tag(end)?;
    let storage = tag.data_type().ok_or_else(|| self.unexpected_char(&tag))?;

    // Decoded strictly: a lossy decode would replace bytes the file holds, and the digest would no longer tell.
    let units: Vec<u16> = match storage {
      DataType::Utf8 => {
        let bytes = self.read_scratch(&tag, end)?;

        let units = match std::str::from_utf8(&bytes) {
          Ok(text) => {
            // A code unit comes from at least one byte, so the payload's own length bounds a forged `n`.
            let mut units = Vec::with_capacity(n.min(bytes.len()));
            units.extend(text.encode_utf16());

            Ok(units)
          }
          Err(_) => Err(self.malformed(Malformed::BadText("UTF-8"))),
        };

        self.keep_scratch(bytes);

        units?
      }
      DataType::Utf16 | DataType::UInt16 => self.read_values(&tag, n, end)?,
      DataType::Utf32 => {
        let points: Vec<u32> = self.read_all(&tag, end)?;
        let text: Option<String> = points.into_iter().map(char::from_u32).collect();

        text
          .ok_or_else(|| self.malformed(Malformed::BadText("UTF-32")))?
          .encode_utf16()
          .collect()
      }
      // Latin-1: every byte is the code point of the same value.
      DataType::UInt8 | DataType::Int8 => {
        self.expect_values::<u8>(&tag, n)?;

        let bytes = self.read_scratch(&tag, end)?;
        let units = bytes.iter().map(|&byte| u16::from(byte)).collect();
        self.keep_scratch(bytes);

        units
      }
      _ => return Err(self.unexpected_char(&tag)),
    };

    // UTF-8 and UTF-32 payloads carry no count of their own; the decoded code units must fill the dims exactly.
    if units.len() != n {
      return Err(self.malformed(Malformed::LengthMismatch {
        expected: n as u64,
        found: units.len() as u64,
      }));
    }

    Ok(Char { dims, storage, units })
  }

  /// The error for a char payload whose storage type no char can have.
  ///
  /// # Arguments
  ///
  /// * `tag` - The payload's tag, whose type code the error reports.
  fn unexpected_char(&self, tag: &Tag) -> MatError {
    self.malformed(Malformed::UnexpectedType {
      expected: "a char storage type",
      found: tag.dtype,
    })
  }
}
