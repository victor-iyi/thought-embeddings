//! Decoding `miMATRIX` elements into [`Value`]s.
//!
//! Every non-empty `miMATRIX` opens with array flags, dimensions and a name ([`MatrixHeader`]); its payload follows,
//! by class: numeric parts, char data, or child `miMATRIX` elements for cells and structs. Children are read
//! recursively up to [`MAX_DEPTH`] levels.

mod header;
mod payload;

use std::io::Read;

use super::error::{Malformed, MatError, Result};
use super::stream::{Segment, Stream};
use super::types::{ArrayClass, ArrayFlags, DataType, Dims};
use super::value::{Cell, Logical, Numeric, Struct, Value};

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

  /// Checks that `count` children of at least one tag each fit before `end`.
  ///
  /// Returns the capacity to reserve, at most [`RESERVE_CHILDREN`].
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
}
