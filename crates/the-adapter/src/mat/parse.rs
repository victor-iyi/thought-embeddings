//! Decoding `miMATRIX` elements into [`Value`]s.
//!
//! Every non-empty `miMATRIX` opens with array flags, dimensions and a name ([`MatrixHeader`]); its payload follows,
//! by class: numeric parts, char data, or child `miMATRIX` elements for cells and structs. Children are read
//! recursively up to [`MAX_DEPTH`] levels.

use std::io::Read;

use super::error::{Malformed, MatError, Result};
use super::stream::{Segment, Stream, Tag};
use super::types::{ArrayClass, ArrayFlags, DataType, Dims, NumericClass};
use super::value::{Cell, Char, Data, Logical, Numeric, Struct, Value};

// MATLAB data rarely nests beyond a handful of levels; the limit stops a forged file from overflowing the stack.
/// How deeply arrays may nest (a top-level variable is depth 1); deeper is [`Malformed::DepthExceeded`].
///
/// # Examples
///
/// ```
/// assert_eq!(the_adapter::mat::MAX_DEPTH, 32);
/// ```
pub const MAX_DEPTH: usize = 32;

// Capacity reserved up front for cell and struct children; more grows as children actually arrive, so a forged
// element count cannot reserve memory the input does not back.
/// The most cell or struct children a value reserves room for before they are read.
const RESERVE_CHILDREN: usize = 4096;

// An element of a struct array with no fields occupies no bytes, so nothing in the input bounds how many there are:
// a 200-byte file can claim 2^62 of them. A million empty elements is far beyond any real file and reads in moments.
/// The most elements a struct array with no fields may have; more is [`Malformed::FieldlessStruct`].
pub const MAX_FIELDLESS_ELEMENTS: usize = 1 << 20;

// Every MATLAB array of up to four dims (nearly all of them) is read without a heap allocation, as `Dims` keeps four
// inline.
/// The most dimensions a matrix header decodes from a stack buffer.
const STACK_DIMS: usize = 4;

/// The array-flags, dimensions and name subelements that open every non-empty `miMATRIX`.
#[derive(Debug, Clone)]
pub(crate) struct MatrixHeader {
  /// The array's class.
  pub class: ArrayClass,
  /// Its flag bits (complex, global, logical).
  pub flags: ArrayFlags,
  /// Its dimensions.
  pub dims: Dims,
  /// The product of `dims`, checked not to overflow.
  pub numel: usize,
  /// Its name; empty for a nested array, or when the caller did not keep it.
  pub name: String,
}

impl<S: Read> Stream<S> {
  /// Reads the array flags, dimensions and (when `keep_name`) the name of a matrix ending at `end`.
  ///
  /// # Arguments
  ///
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  /// * `keep_name` - Whether to decode the name (a top-level variable's); a nested array's name is skipped unread.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::UnexpectedType`] for a subelement of the wrong type,
  /// [`Malformed::UnknownClass`] for an unknown class code, [`Malformed::BadDims`] for missing or negative
  /// dimensions, and [`Malformed::DimsOverflow`] if their product overflows; else as [`Stream::read_tag`] and
  /// [`Stream::read_values`].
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

    let dims = if tag.len.is_multiple_of(4) && tag.len as usize <= 4 * STACK_DIMS {
      self.read_few_dims(&tag, end)?
    } else {
      let raw: Vec<i32> = self.read_all(&tag, end)?;

      if raw.is_empty() {
        return Err(self.malformed(Malformed::BadDims("no dimensions")));
      }

      let dims: Vec<u32> = raw
        .iter()
        .map(|&d| u32::try_from(d))
        .collect::<std::result::Result<_, _>>()
        .map_err(|_| self.malformed(Malformed::BadDims("negative dimension")))?;

      Dims::new(&dims)
    };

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

  /// Reads the dimensions of `tag`, a whole number of at most [`STACK_DIMS`] `miINT32`s, from a stack buffer: what
  /// [`Stream::read_all`] would read, without allocating.
  ///
  /// # Arguments
  ///
  /// * `tag` - The dimensions' tag, just read.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::BadDims`] for no or a negative dimension; else as
  /// [`Stream::read_exact`] and [`Stream::finish`].
  fn read_few_dims(&mut self, tag: &Tag, end: u64) -> Result<Dims> {
    let len = tag.len as usize;
    let mut raw = [0_u8; 4 * STACK_DIMS];

    match tag.small {
      Some(inline) => raw[..len].copy_from_slice(&inline[..len]),
      None => self.read_exact(&mut raw[..len])?,
    }

    self.finish(tag, end)?;

    if len == 0 {
      return Err(self.malformed(Malformed::BadDims("no dimensions")));
    }

    let mut dims = [0_u32; STACK_DIMS];

    for (dim, &bytes) in dims.iter_mut().zip(raw[..len].as_chunks::<4>().0) {
      *dim = u32::try_from(self.u32(bytes).cast_signed())
        .map_err(|_| self.malformed(Malformed::BadDims("negative dimension")))?;
    }

    Ok(Dims::new(&dims[..len / 4]))
  }

  /// Skips the payload of `tag` (nothing, for a small element) and its padding.
  ///
  /// # Arguments
  ///
  /// * `tag` - The tag just read, whose payload is next.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  ///
  /// # Errors
  ///
  /// As [`Stream::skip`].
  fn skip_payload(&mut self, tag: &Tag, end: u64) -> Result<()> {
    if tag.small.is_none() {
      self.skip(u64::from(tag.len))?;
    }

    self.finish(tag, end)
  }

  /// Reads the payload of a matrix whose header is `header`, ending at `end`, at nesting `depth`.
  ///
  /// # Arguments
  ///
  /// * `header` - The matrix's header, just read by [`Stream::read_matrix_header`].
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  /// * `depth` - The nesting level of this matrix: 1 for a top-level variable, one more per enclosing cell or struct.
  ///
  /// # Errors
  ///
  /// [`MatError::Unsupported`] for object, sparse, function-handle and opaque classes; [`MatError::Malformed`] with
  /// [`Malformed::BadLogical`] for a logical value other than 0 or 1, [`Malformed::LossyStorage`] for a stored value
  /// its class cannot hold, [`Malformed::FieldlessStruct`] or [`Malformed::DimsOverflow`] for a struct array's
  /// element count, and [`Malformed::ElementBeyondParent`] if the children cannot fit before `end`; else whatever
  /// reading a part, char payload, field names or child raises.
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
  ///
  /// # Arguments
  ///
  /// * `numel` - The array's element count.
  /// * `fields` - Its number of fields.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::FieldlessStruct`] if `fields` is 0 and `numel` exceeds the limit.
  pub(crate) fn check_fieldless(&self, numel: usize, fields: usize) -> Result<()> {
    if fields > 0 || numel <= MAX_FIELDLESS_ELEMENTS {
      return Ok(());
    }

    Err(self.malformed(Malformed::FieldlessStruct {
      numel: numel as u64,
      limit: MAX_FIELDLESS_ELEMENTS as u64,
    }))
  }

  /// Checks that `count` children of at least one tag each fit before `end`; returns the capacity to reserve, at most
  /// [`RESERVE_CHILDREN`].
  ///
  /// # Arguments
  ///
  /// * `count` - The number of child elements the dimensions (and, for a struct, the fields) promise.
  /// * `end` - The stream offset (inflated, for a compressed element) past which no byte of this matrix may lie: the
  ///   end of its own element.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::ElementBeyondParent`] (`len` is `count` 8-byte tags) if they cannot
  /// fit, before any child is read.
  fn children(&self, count: usize, end: u64) -> Result<usize> {
    let remaining = end.saturating_sub(self.pos());
    let needed = (count as u64).saturating_mul(8);

    if needed > remaining {
      return Err(self.malformed(Malformed::ElementBeyondParent { len: needed, remaining }));
    }

    Ok(count.min(RESERVE_CHILDREN))
  }

  /// Reads one nested `miMATRIX` element (a cell element or a struct field) at nesting `depth` that must end by `end`.
  ///
  /// A zero-byte element is [`Value::Empty`]. Bytes its element holds after the payload are skipped, as is its
  /// padding.
  ///
  /// # Arguments
  ///
  /// * `end` - The end of the parent element: the child, tag included, must lie before it.
  /// * `depth` - The nesting level of this matrix: 1 for a top-level variable, one more per enclosing cell or struct.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::UnexpectedType`] if the element is not `miMATRIX`,
  /// [`Malformed::BadTag`] if it is a small element, and [`Malformed::DepthExceeded`] if `depth` exceeds
  /// [`MAX_DEPTH`]; else as [`Stream::read_matrix_header`] and [`Stream::read_matrix_body`].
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

  /// Converts `data`, read as `storage`, to the array's `class` (see [`Data::into_class`]).
  ///
  /// # Arguments
  ///
  /// * `data` - The values as stored.
  /// * `class` - The array's class, from its flags.
  /// * `storage` - The type `data` was stored as, for the error.
  ///
  /// # Errors
  ///
  /// [`MatError::Malformed`] with [`Malformed::LossyStorage`] if any value has no exact equal in `class`.
  fn to_class(&self, data: Data, class: NumericClass, storage: DataType) -> Result<Data> {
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
