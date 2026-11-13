//! Streaming a top-level struct array one element at a time.

use std::io::BufRead;
use std::sync::Arc;
use std::time::Duration;

use super::header::VariableHeader;
use super::variable::{Body, BodyStream, Position, Progress, Variable};
use crate::mat::error::{MatError, Result};
use crate::mat::stream::Segment;
use crate::mat::types::ArrayClass;
use crate::mat::value::Value;

impl<'a, R: BufRead> Variable<'a, R> {
  /// Streams a struct array one element at a time, so memory is bounded by one element.
  ///
  /// # Errors
  ///
  /// [`MatError::WrongClass`] if the variable is not a struct array; else as [`Variable::read`] for the
  /// field names, and for the end of a compressed array that has no elements (its checksum is verified here).
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::testing::{WriteOptions, write_mat};
  /// use the_adapter::mat::{Char, Dims, MatFile, Struct, Value};
  ///
  /// let trials = Value::Struct(Struct {
  ///   dims: Dims::row(2),
  ///   fields: vec!["content".into()],
  ///   values: vec![Value::Char(Char::from_text("one")), Value::Char(Char::from_text("two"))],
  /// });
  /// let bytes = write_mat(&[("trials", &trials)], WriteOptions::default())?;
  ///
  /// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
  /// let mut reader = file.next_variable()?.expect("the file holds it").into_struct_array()?;
  /// // Resolve the field once, then index every element.
  /// let content = reader.field_index("content").expect("the array has the field");
  ///
  /// let mut texts = Vec::new();
  /// while let Some(element) = reader.next_element()? {
  ///   texts.push(element.value(content).and_then(Value::as_char).map(Char::text));
  /// }
  /// assert_eq!(texts, [Some("one".to_owned()), Some("two".to_owned())]);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn into_struct_array(mut self) -> Result<StructArrayReader<'a, R>> {
    let matrix = match self.matrix.take() {
      Some(matrix) if matrix.class == ArrayClass::Struct => matrix,
      other => {
        return Err(MatError::WrongClass {
          name: self.header.name,
          expected: "struct",
          found: other.map_or("empty", |m| m.class.name()),
        });
      }
    };

    let fields = self.stream.read_field_names(self.end)?;
    self.stream.check_fieldless(matrix.numel, fields.len())?;

    // With no element to read, the field names were the array's last bytes.
    if matrix.numel == 0 {
      self.stream.expect_end()?;
    }

    self.stream.names.push(fields.clone());

    Ok(StructArrayReader {
      progress: Progress {
        data: self.data,
        stored_len: self.header.stored_len,
      },
      header: self.header,
      fields: fields.into(),
      stream: self.stream,
      end: self.end,
      len: matrix.numel,
      next: 0,
      failed: false,
    })
  }
}

/// One element of a struct array, with the array's field names.
///
/// The field names are shared by every element of the array, so an element costs only its values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructElement {
  /// The element's linear (column-major) index, from 0.
  index: usize,
  /// The array's field names, in file order.
  fields: Arc<[String]>,
  /// The element's values, in field order.
  values: Vec<Value>,
}

impl StructElement {
  /// The element's linear (column-major) index, from 0.
  #[must_use]
  pub fn index(&self) -> usize {
    self.index
  }

  /// The field names, in file order.
  #[must_use]
  pub fn fields(&self) -> &[String] {
    &self.fields
  }

  /// The field values, in field order.
  #[must_use]
  pub fn values(&self) -> &[Value] {
    &self.values
  }

  /// The value of the field named `field`, if the array has it.
  ///
  /// This searches the field names on every call. To read the same field of many elements, resolve it once with
  /// [`StructArrayReader::field_index`] and use [`StructElement::value`].
  #[must_use]
  pub fn get(&self, field: &str) -> Option<&Value> {
    self.values.get(self.fields.iter().position(|f| f == field)?)
  }

  /// The value of the field at position `field` of the array's field names; `None` past the last field.
  ///
  /// # Arguments
  ///
  /// * `field` - The field's position, from [`StructArrayReader::field_index`].
  #[must_use]
  pub fn value(&self, field: usize) -> Option<&Value> {
    self.values.get(field)
  }

  /// `(name, value)` pairs in field order.
  pub fn iter(&self) -> impl ExactSizeIterator<Item = (&str, &Value)> + '_ {
    self.fields.iter().map(String::as_str).zip(&self.values)
  }

  /// The field values, consuming the element.
  #[must_use]
  pub fn into_values(self) -> Vec<Value> {
    self.values
  }

  /// An element built by another reader of the same values (the MAT v7.3 reader, say).
  ///
  /// # Arguments
  ///
  /// * `index` - The element's linear (column-major) index in its array.
  /// * `fields` - The array's field names, shared by its elements.
  /// * `values` - The element's values, one per field, in field order (not checked here).
  ///
  /// # Examples
  ///
  /// ```
  /// use std::sync::Arc;
  ///
  /// use the_adapter::mat::{Char, StructElement, Value};
  ///
  /// let element = StructElement::new(0, Arc::from(["content".to_owned()]), vec![Value::Char(Char::from_text("hi"))]);
  /// assert_eq!(element.get("content").and_then(Value::as_char).map(Char::text).as_deref(), Some("hi"));
  /// assert_eq!(element.value(0), element.get("content"));
  /// ```
  #[must_use]
  pub fn new(index: usize, fields: Arc<[String]>, values: Vec<Value>) -> Self {
    Self { index, fields, values }
  }
}

/// Streams the elements of a top-level struct array in linear (column-major) order.
///
/// After an error the reader yields nothing more: the stream position inside the element is unknown.
///
/// A compressed array's checksum can only be verified at the end of its zlib stream, so it is verified together
/// with the last element: if it does not match, the last element is not returned and its place is taken by
/// [`MatError::Corrupt`]. A consumer that stops on the first error therefore never accepts an array whose bytes
/// were altered.
///
/// # Examples
///
/// Streaming an array while reporting how far the file has been read:
///
/// ```
/// use std::io::Cursor;
/// use std::time::Instant;
///
/// use the_adapter::mat::testing::{WriteOptions, write_mat};
/// use the_adapter::mat::{Data, Dims, MatFile, Numeric, Struct, Value};
///
/// let trials = Value::Struct(Struct {
///   dims: Dims::row(3),
///   fields: vec!["samples".into()],
///   values: (0..3_u8).map(|i| Value::Numeric(Numeric::new([1, 4], Data::F32(vec![f32::from(i); 4])))).collect(),
/// });
/// let bytes = write_mat(&[("trials", &trials)], WriteOptions::default())?;
/// let len = bytes.len() as u64;
///
/// let started = Instant::now();
/// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
/// let mut reader = file.struct_array("trials")?.expect("the file holds it");
/// assert_eq!((reader.len(), reader.header().compressed), (3, true));
///
/// let mut progress = Vec::new();
/// while let Some(element) = reader.next_element()? {
///   assert_eq!(element.values().len(), 1);
///   // Bytes of the file consumed so far: what a progress bar shows against the file's length.
///   progress.push(reader.position().input);
/// }
///
/// assert!(progress.is_sorted());
/// assert_eq!(progress.last(), Some(&len), "the whole file was read, its checksum included");
/// // The time the inflater took is kept apart, to compare a parse with the inflate it cannot avoid.
/// assert!(reader.inflate_time() <= started.elapsed());
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct StructArrayReader<'a, R: BufRead> {
  /// The variable's header.
  header: VariableHeader,
  /// The array's field names, shared with every element read.
  fields: Arc<[String]>,
  /// The element's data, positioned at the next struct element.
  stream: BodyStream<'a, R>,
  /// For [`StructArrayReader::position`].
  progress: Progress,
  /// End of the matrix in the stream's coordinates.
  end: u64,
  /// The number of elements in the array.
  len: usize,
  /// The index of the next element to read.
  next: usize,
  /// Whether an element failed to read; the reader then yields nothing more.
  failed: bool,
}

impl<R: BufRead> StructArrayReader<'_, R> {
  /// The variable's header.
  #[must_use]
  pub fn header(&self) -> &VariableHeader {
    &self.header
  }

  /// The struct array's field names.
  #[must_use]
  pub fn fields(&self) -> &[String] {
    &self.fields
  }

  /// The position of the field named `name` in [`StructArrayReader::fields`], if the array has it.
  ///
  /// Every element of the array has the same fields in the same order, so the position found once is good for all
  /// of them: pass it to [`StructElement::value`].
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::testing::{WriteOptions, write_mat};
  /// use the_adapter::mat::{Char, Dims, MatFile, Struct, Value};
  ///
  /// let words = Value::Struct(Struct {
  ///   dims: Dims::row(2),
  ///   fields: vec!["content".into(), "note".into()],
  ///   values: ["see", "a", "spot", "b"].map(|text| Value::Char(Char::from_text(text))).into(),
  /// });
  /// let mut file = MatFile::from_reader(Cursor::new(write_mat(&[("words", &words)], WriteOptions::default())?))?;
  /// let mut reader = file.struct_array("words")?.expect("the file holds it");
  ///
  /// // Resolve the field once, then index every element with it.
  /// let content = reader.field_index("content").expect("the array has the field");
  /// let mut texts = Vec::new();
  ///
  /// while let Some(element) = reader.next_element()? {
  ///   texts.push(element.value(content).and_then(Value::as_char).map(Char::text));
  /// }
  ///
  /// assert_eq!(texts, [Some("see".to_owned()), Some("spot".to_owned())]);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  #[must_use]
  pub fn field_index(&self, name: &str) -> Option<usize> {
    self.fields.iter().position(|field| field == name)
  }

  /// The number of elements in the array.
  #[must_use]
  pub fn len(&self) -> usize {
    self.len
  }

  /// Whether the array has no elements.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len == 0
  }

  /// How far the reader has got.
  #[must_use]
  pub fn position(&self) -> Position {
    self.progress.position(&self.stream)
  }

  /// Time spent inflating (reading the compressed input included) so far; zero for an uncompressed element.
  #[must_use]
  pub fn inflate_time(&self) -> Duration {
    match self.stream.get_ref().get_ref() {
      Body::Zlib(_, spent) => *spent,
      Body::Plain(_) => Duration::ZERO,
    }
  }

  /// Reads the next element, or `None` after the last.
  ///
  /// # Errors
  ///
  /// As [`Variable::read`], for this element's values; for the last element also for the end of the array (a
  /// compressed array's checksum). After an error the reader stops: later calls return `Ok(None)`.
  pub fn next_element(&mut self) -> Result<Option<StructElement>> {
    if self.failed || self.next >= self.len {
      return Ok(None);
    }

    let index = self.next;
    let mut result = self.read_element(index);

    // The last element's bytes are the array's last, so only now can the end of the array be checked.
    if result.is_ok()
      && index + 1 == self.len
      && let Err(error) = self.stream.expect_end()
    {
      result = Err(error);
    }

    self.failed = result.is_err();
    self.next += 1;

    result.map(Some)
  }

  /// Each element with the reader's [`Position`] just after it was read.
  ///
  /// For a consumer that hands the reader to another thread (see [`ahead`](crate::ahead())) and so cannot ask it
  /// for [`StructArrayReader::position`] while it reads: the position travels with the element.
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::ahead;
  /// use the_adapter::mat::testing::{WriteOptions, write_mat};
  /// use the_adapter::mat::{Data, Dims, MatError, MatFile, Numeric, Struct, Value};
  ///
  /// let trials = Value::Struct(Struct {
  ///   dims: Dims::row(3),
  ///   fields: vec!["id".into()],
  ///   values: (0..3).map(|i| Value::Numeric(Numeric::new([1, 1], Data::F64(vec![f64::from(i)])))).collect(),
  /// });
  /// let bytes = write_mat(&[("trials", &trials)], WriteOptions::default())?;
  /// let len = bytes.len() as u64;
  ///
  /// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
  /// let mut reader = file.next_variable()?.expect("the file holds it").into_struct_array()?;
  ///
  /// // Elements are decoded one step ahead of the closure that uses them.
  /// let (mut seen, mut consumed) = (Vec::new(), 0);
  /// ahead(reader.positioned(), |(element, position)| {
  ///   seen.push(element.index());
  ///   consumed = position.input;
  ///   Ok::<(), MatError>(())
  /// })?;
  ///
  /// assert_eq!(seen, [0, 1, 2]);
  /// assert_eq!(consumed, len, "the whole file was read");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn positioned(&mut self) -> impl Iterator<Item = Result<(StructElement, Position)>> + '_ {
    std::iter::from_fn(move || {
      let element = self.next_element().transpose()?;

      // Named in full: the reader is also an iterator, whose own `position` searches it.
      Some(element.map(|element| (element, StructArrayReader::position(self))))
    })
  }

  /// Reads element `index`'s field values from the stream, with the element and each field on the path.
  ///
  /// The array is the top-level variable (depth 1), so each field value is read at depth 2.
  ///
  /// # Arguments
  ///
  /// * `index` - The element's linear (column-major) index, from 0, for the error path.
  ///
  /// # Errors
  ///
  /// Any [`MatError`] [`Stream::read_child`] raises for a field value.
  ///
  /// [`Stream::read_child`]: crate::mat::stream::Stream::read_child
  fn read_element(&mut self, index: usize) -> Result<StructElement> {
    let mut values = Vec::with_capacity(self.fields.len());

    self.stream.path.push(Segment::Element {
      index,
      single: self.len == 1,
    });

    for field in 0..self.fields.len() {
      self.stream.path.push(Segment::Field { level: 0, index: field });
      values.push(self.stream.read_child(self.end, 2)?);
      self.stream.path.pop();
    }

    self.stream.path.pop();

    Ok(StructElement {
      index,
      fields: Arc::clone(&self.fields),
      values,
    })
  }
}

impl<R: BufRead> Iterator for StructArrayReader<'_, R> {
  type Item = Result<StructElement>;

  fn next(&mut self) -> Option<Self::Item> {
    self.next_element().transpose()
  }

  fn size_hint(&self) -> (usize, Option<usize>) {
    let left = if self.failed { 0 } else { self.len - self.next };
    (0, Some(left))
  }
}
