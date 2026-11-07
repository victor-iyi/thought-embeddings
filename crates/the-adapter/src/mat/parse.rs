//! Decoding `miMATRIX` elements into [`Value`]s.

use std::io::Read;

use super::error::{Malformed, MatError, Result};
use super::stream::{Segment, Stream, Tag};
use super::types::{ArrayClass, ArrayFlags, DataType, Dims, NumericClass};
use super::value::{Cell, Char, Data, Logical, Numeric, Struct, Value};

/// How deeply arrays may nest (a top-level variable is depth 1).
pub const MAX_DEPTH: usize = 32;

// Capacity reserved up front for cell and struct children; more grows as children actually arrive, so a forged
// element count cannot reserve memory the input does not back.
const RESERVE_CHILDREN: usize = 4096;

// An element of a struct array with no fields occupies no bytes, so nothing in the input bounds how many there are:
// a 200-byte file can claim 2^62 of them. A million empty elements is far beyond any real file and reads in moments.
/// The most elements a struct array with no fields may have.
pub const MAX_FIELDLESS_ELEMENTS: usize = 1 << 20;

/// The array-flags, dimensions and name subelements that open every non-empty `miMATRIX`.
#[derive(Debug, Clone)]
pub(crate) struct MatrixHeader {
  pub class: ArrayClass,
  pub flags: ArrayFlags,
  pub dims: Dims,
  pub numel: usize,
  pub name: String,
}

impl<S: Read> Stream<S> {
  /// Reads the array flags, dimensions and (when `keep_name`) the name of a matrix ending at `end`.
  pub fn read_matrix_header(&mut self, end: u64, keep_name: bool) -> Result<MatrixHeader> {
    let tag = self.read_tag(end)?;
    if tag.dtype != DataType::UInt32.code() || tag.len != 8 || tag.small.is_some() {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "8-byte miUINT32 array flags",
        found: tag.dtype,
      }));
    }
    let words: [u8; 8] = self.read_array()?;
    let word = self.u32([words[0], words[1], words[2], words[3]]);
    let code = word.to_le_bytes();
    let class = ArrayClass::from_code(code[0]).ok_or_else(|| self.malformed(Malformed::UnknownClass(code[0])))?;
    let flags = ArrayFlags::from_byte(code[1]);

    let tag = self.read_tag(end)?;
    if tag.dtype != DataType::Int32.code() {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "miINT32 dimensions",
        found: tag.dtype,
      }));
    }
    let raw: Vec<i32> = self.read_all(&tag, end)?;
    if raw.is_empty() {
      return Err(self.malformed(Malformed::BadDims("no dimensions")));
    }
    let dims: Vec<u32> = raw
      .iter()
      .map(|&d| u32::try_from(d))
      .collect::<std::result::Result<_, _>>()
      .map_err(|_| self.malformed(Malformed::BadDims("negative dimension")))?;
    let dims = Dims::new(&dims);
    let numel = dims
      .checked_numel()
      .ok_or_else(|| self.malformed(Malformed::DimsOverflow))?;

    let tag = self.read_tag(end)?;
    if tag.dtype != DataType::Int8.code() && tag.dtype != DataType::UInt8.code() {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "miINT8 array name",
        found: tag.dtype,
      }));
    }
    let name = if keep_name {
      String::from_utf8_lossy(&self.read_bytes(&tag, end)?).into_owned()
    } else {
      self.skip_payload(&tag, end)?;
      String::new()
    };

    Ok(MatrixHeader {
      class,
      flags,
      dims,
      numel,
      name,
    })
  }

  fn skip_payload(&mut self, tag: &Tag, end: u64) -> Result<()> {
    if tag.small.is_none() {
      self.skip(u64::from(tag.len))?;
    }
    self.finish(tag, end)
  }

  /// Reads the payload of a matrix whose header is `header`, ending at `end`.
  pub fn read_matrix_body(&mut self, header: MatrixHeader, end: u64, depth: usize) -> Result<Value> {
    let MatrixHeader {
      class,
      flags,
      dims,
      numel,
      ..
    } = header;
    match class {
      ArrayClass::Numeric(_) if flags.logical => {
        let (storage, data) = self.read_part(numel, end)?;
        let data = data.to_logical().ok_or_else(|| self.malformed(Malformed::BadLogical))?;
        Ok(Value::Logical(Logical { dims, storage, data }))
      }
      ArrayClass::Numeric(class) => {
        let (storage, real) = self.read_part(numel, end)?;
        let real = self.to_class(real, class, storage)?;
        let imag = if flags.complex {
          let (storage, imag) = self.read_part(numel, end)?;
          Some((storage, self.to_class(imag, class, storage)?))
        } else {
          None
        };
        Ok(Value::Numeric(Numeric {
          dims,
          storage,
          real,
          imag,
        }))
      }
      ArrayClass::Char => self.read_char(dims, numel, end).map(Value::Char),
      ArrayClass::Cell => {
        let mut items = Vec::with_capacity(self.children(numel, end)?);
        for index in 0..numel {
          self.path.push(Segment::Cell(index));
          items.push(self.read_child(end, depth + 1)?);
          self.path.pop();
        }
        Ok(Value::Cell(Cell { dims, items }))
      }
      ArrayClass::Struct => {
        let fields = self.read_field_names(end)?;
        self.check_fieldless(numel, fields.len())?;
        let count = numel
          .checked_mul(fields.len())
          .ok_or_else(|| self.malformed(Malformed::DimsOverflow))?;
        let mut values = Vec::with_capacity(self.children(count, end)?);
        let level = self.names.len();
        let nfields = fields.len();
        self.names.push(fields);
        for index in 0..numel {
          self.path.push(Segment::Element {
            index,
            single: numel == 1,
          });
          for field in 0..nfields {
            self.path.push(Segment::Field { level, index: field });
            values.push(self.read_child(end, depth + 1)?);
            self.path.pop();
          }
          self.path.pop();
        }
        let fields = self.names.pop().unwrap_or_default();
        Ok(Value::Struct(Struct { dims, fields, values }))
      }
      ArrayClass::Object | ArrayClass::Sparse | ArrayClass::Function | ArrayClass::Opaque => {
        Err(MatError::Unsupported {
          class,
          at: Box::new(self.location()),
        })
      }
    }
  }

  /// Refuses a struct array with no fields and more than [`MAX_FIELDLESS_ELEMENTS`] elements.
  pub(crate) fn check_fieldless(&self, numel: usize, fields: usize) -> Result<()> {
    if fields > 0 || numel <= MAX_FIELDLESS_ELEMENTS {
      return Ok(());
    }

    Err(self.malformed(Malformed::FieldlessStruct {
      numel: numel as u64,
      limit: MAX_FIELDLESS_ELEMENTS as u64,
    }))
  }

  /// Checks that `count` children of at least one tag each fit before `end`; returns the capacity to reserve.
  fn children(&self, count: usize, end: u64) -> Result<usize> {
    let remaining = end.saturating_sub(self.pos());
    let needed = (count as u64).saturating_mul(8);
    if needed > remaining {
      return Err(self.malformed(Malformed::ElementBeyondParent { len: needed, remaining }));
    }

    Ok(count.min(RESERVE_CHILDREN))
  }

  /// Reads one nested `miMATRIX` element (a cell element or a struct field) that must end by `end`.
  pub fn read_child(&mut self, end: u64, depth: usize) -> Result<Value> {
    let tag = self.read_tag(end)?;
    if tag.dtype != DataType::Matrix.code() {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "miMATRIX",
        found: tag.dtype,
      }));
    }
    if tag.small.is_some() {
      return Err(self.malformed(Malformed::BadTag {
        dtype: tag.dtype,
        len: tag.len,
      }));
    }
    if tag.len == 0 {
      return Ok(Value::Empty);
    }
    if depth > MAX_DEPTH {
      return Err(self.malformed(Malformed::DepthExceeded { limit: MAX_DEPTH }));
    }

    let child_end = self.pos() + u64::from(tag.len);
    let header = self.read_matrix_header(child_end, false)?;
    let value = self.read_matrix_body(header, child_end, depth)?;
    // Bytes a writer left after the payload (normally none) belong to this element.
    let rest = child_end.saturating_sub(self.pos());
    if rest > 0 {
      self.skip(rest)?;
    }
    self.finish(&tag, end)?;

    Ok(value)
  }

  /// Reads a struct's field-name length and field names.
  pub fn read_field_names(&mut self, end: u64) -> Result<Vec<String>> {
    let tag = self.read_tag(end)?;
    if tag.dtype != DataType::Int32.code() || tag.len != 4 {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "miINT32 field-name length",
        found: tag.dtype,
      }));
    }
    let width: Vec<i32> = self.read_values(&tag, 1, end)?;
    let width = usize::try_from(width.first().copied().unwrap_or(-1))
      .map_err(|_| self.malformed(Malformed::BadFieldNames("negative length")))?;

    let tag = self.read_tag(end)?;
    if tag.dtype != DataType::Int8.code() && tag.dtype != DataType::UInt8.code() {
      return Err(self.malformed(Malformed::UnexpectedType {
        expected: "miINT8 field names",
        found: tag.dtype,
      }));
    }
    let bytes = self.read_bytes(&tag, end)?;
    if width == 0 {
      return if bytes.is_empty() {
        Ok(Vec::new())
      } else {
        Err(self.malformed(Malformed::BadFieldNames("zero width")))
      };
    }
    if bytes.len() % width != 0 {
      return Err(self.malformed(Malformed::BadFieldNames("length is not a multiple of the width")));
    }

    bytes
      .chunks_exact(width)
      .map(|chunk| {
        let len = chunk.iter().position(|&b| b == 0).unwrap_or(chunk.len());
        String::from_utf8(chunk[..len].to_vec()).map_err(|_| self.malformed(Malformed::BadFieldNames("not UTF-8")))
      })
      .collect()
  }

  /// Reads one numeric payload of `n` values in its storage type.
  fn read_part(&mut self, n: usize, end: u64) -> Result<(DataType, Data)> {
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

  fn to_class(&self, data: Data, class: NumericClass, storage: DataType) -> Result<Data> {
    data
      .into_class(class)
      .ok_or_else(|| self.malformed(Malformed::LossyStorage { class, storage }))
  }

  fn read_char(&mut self, dims: Dims, n: usize, end: u64) -> Result<Char> {
    let tag = self.read_tag(end)?;
    let storage = tag.data_type().ok_or_else(|| self.unexpected_char(&tag))?;
    // Decoded strictly: a lossy decode would replace bytes the file holds, and the digest would no longer tell.
    let units: Vec<u16> = match storage {
      DataType::Utf8 => String::from_utf8(self.read_bytes(&tag, end)?)
        .map_err(|_| self.malformed(Malformed::BadText("UTF-8")))?
        .encode_utf16()
        .collect(),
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
      DataType::UInt8 | DataType::Int8 => self
        .read_values::<u8>(&tag, n, end)?
        .into_iter()
        .map(u16::from)
        .collect(),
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

  fn unexpected_char(&self, tag: &Tag) -> MatError {
    self.malformed(Malformed::UnexpectedType {
      expected: "a char storage type",
      found: tag.dtype,
    })
  }
}
