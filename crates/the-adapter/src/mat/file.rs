//! Opening a MAT v5 file and streaming its top-level variables.
//!
//! [`MatFile`] reads the 128-byte [`Header`], then one top-level element at a time: [`MatFile::next_variable`] reads a
//! variable's [`VariableHeader`] and hands back a [`Variable`] whose payload is decoded only when asked. A variable
//! dropped unread costs nothing more: the next one is found by seeking past it.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use flate2::bufread::ZlibDecoder;

use super::error::{Location, Malformed, MatError, Result};
use super::parse::MatrixHeader;
use super::stream::{Segment, Stream};
use super::types::{ArrayClass, ArrayFlags, ByteOrder, DataType, Dims};
use super::value::Value;

/// Size in bytes of the header that opens every MAT v5 file; the first variable starts here.
pub const HEADER_LEN: u64 = 128;

// One large read buffer on the file keeps the inflater fed with few syscalls (a corpus file is up to 1.4 GB).
/// The read buffer on the file (1 MiB).
const FILE_BUFFER: usize = 1 << 20;
// The parser's buffer over the inflated stream: tags and small payloads are served from it; large payloads bypass it.
/// The parser's buffer over an element's (inflated) data (256 KiB).
const STREAM_BUFFER: usize = 256 << 10;

/// The 128-byte file header.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::testing::header;
/// use the_adapter::mat::{ByteOrder, Header};
///
/// let bytes: [u8; 128] = header(ByteOrder::Big).try_into().expect("128 bytes");
/// let parsed = Header::parse(&bytes)?;
/// assert_eq!((parsed.order, parsed.version), (ByteOrder::Big, 0x0100));
/// assert!(parsed.text.starts_with("MATLAB 5.0 MAT-file"));
/// # Ok::<(), the_adapter::mat::MatError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
  /// The descriptive text (platform, creation date), trailing spaces removed.
  pub text: String,
  /// The subsystem data offset field, as stored.
  pub subsystem_offset: [u8; 8],
  /// The version field (always `0x0100` for MAT v5).
  pub version: u16,
  /// The byte order of every number in the file.
  pub order: ByteOrder,
}

impl Header {
  /// Parses the header bytes.
  ///
  /// # Arguments
  ///
  /// * `bytes` - The first 128 bytes of the file.
  ///
  /// # Errors
  ///
  /// [`MatError::NotMat`] if the endian indicator is missing, the version is not `0x0100` (v7.3 files are HDF5),
  /// or any of the first 4 bytes is zero (a MAT v4 file, whose first word is a small binary type code).
  pub fn parse(bytes: &[u8; 128]) -> Result<Self> {
    let order = match &bytes[126..128] {
      b"IM" => ByteOrder::Little,
      b"MI" => ByteOrder::Big,
      _ => return Err(MatError::NotMat("no IM/MI endian indicator at byte 126".into())),
    };

    let version = order.u16([bytes[124], bytes[125]]);

    if version != 0x0100 {
      return Err(MatError::NotMat(format!(
        "version {version:#06x}; only version 0x0100 (MAT v5..v7) is supported, v7.3 files are HDF5"
      )));
    }

    // MAT v4 files have no text header; their first bytes include zeros.
    if bytes[..4].contains(&0) {
      return Err(MatError::NotMat(
        "a zero byte in the header text's first 4 bytes (a MAT v4 file?)".into(),
      ));
    }

    let text = String::from_utf8_lossy(&bytes[..116])
      .trim_end_matches([' ', '\0'])
      .to_owned();

    let mut subsystem_offset = [0; 8];
    subsystem_offset.copy_from_slice(&bytes[116..124]);

    Ok(Self {
      text,
      subsystem_offset,
      version,
      order,
    })
  }
}

/// What a top-level variable is, read without decoding its payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariableHeader {
  /// The variable's name (empty for a zero-byte array).
  pub name: String,
  /// The class, or `None` for a zero-byte array (MATLAB `[]`).
  pub class: Option<ArrayClass>,
  /// The flag bits.
  pub flags: ArrayFlags,
  /// The dimensions (`0x0` for a zero-byte array).
  pub dims: Dims,
  /// File offset of the element's tag.
  pub offset: u64,
  /// Bytes of the element after its tag, as stored (compressed size if compressed).
  pub stored_len: u64,
  /// Whether the element is `miCOMPRESSED`.
  pub compressed: bool,
}

/// A MAT v5 file, read one top-level variable at a time.
///
/// Skipping a variable seeks past it without inflating it, so finding one variable in a large file costs only
/// the headers of the variables before it.
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::mat::testing::{WriteOptions, write_mat};
/// use the_adapter::mat::{Data, MatFile, Numeric, Value};
///
/// let one = Value::Numeric(Numeric::new([1, 1], Data::F64(vec![1.0])));
/// let bytes = write_mat(&[("a", &one), ("b", &one)], WriteOptions::default())?;
///
/// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
/// let names: Vec<String> = file.list()?.into_iter().map(|header| header.name).collect();
/// assert_eq!(names, ["a", "b"]);
/// while let Some(variable) = file.next_variable()? {
///   assert_eq!(variable.read()?, one);
/// }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct MatFile<R = BufReader<File>> {
  /// The input, positioned anywhere: every read seeks first.
  source: R,
  /// The parsed file header.
  header: Header,
  /// File offset of the next top-level tag.
  next: u64,
  /// The input's length in bytes.
  len: u64,
}

impl MatFile {
  /// Opens the file at `path` and reads its header, with a 1 MiB read buffer.
  ///
  /// # Errors
  ///
  /// [`MatError::Open`] if the file cannot be opened, else as [`MatFile::from_reader`].
  pub fn open(path: impl AsRef<Path>) -> Result<Self> {
    let path = path.as_ref();

    let file = File::open(path).map_err(|source| MatError::Open {
      path: path.to_owned(),
      source,
    })?;

    Self::from_reader(BufReader::with_capacity(FILE_BUFFER, file))
  }
}

impl<R: Read + Seek> MatFile<BufReader<R>> {
  /// Reads the header from an unbuffered seekable source (a [`crate::Source`], say), buffered as [`MatFile::open`]
  /// buffers a file.
  ///
  /// # Arguments
  ///
  /// * `source` - The whole MAT file, from its first byte; wrapped in a 1 MiB [`BufReader`] and owned by the result.
  ///
  /// # Errors
  ///
  /// As [`MatFile::from_reader`].
  pub fn buffered(source: R) -> Result<Self> {
    Self::from_reader(BufReader::with_capacity(FILE_BUFFER, source))
  }
}

impl<R: BufRead + Seek> MatFile<R> {
  /// Reads the header from any seekable buffered source (a file, or a [`Cursor`](std::io::Cursor) over bytes).
  ///
  /// # Arguments
  ///
  /// * `source` - The whole MAT file, from its first byte, at any position (it is seeked to its end once, to learn
  ///   its length, then to the start); owned by the result.
  ///
  /// # Errors
  ///
  /// [`MatError::NotMat`] if the input is shorter than the 128-byte header or the header is not MAT v5's
  /// (see [`Header::parse`]); [`MatError::Io`] if seeking or reading fails.
  pub fn from_reader(mut source: R) -> Result<Self> {
    let io = |source: io::Error| MatError::from_io(source, Location::file(0));
    let len = source.seek(SeekFrom::End(0)).map_err(io)?;
    source.seek(SeekFrom::Start(0)).map_err(io)?;

    let mut bytes = [0; 128];

    source.read_exact(&mut bytes).map_err(|e| match e.kind() {
      io::ErrorKind::UnexpectedEof => MatError::NotMat("shorter than the 128-byte header".into()),
      _ => io(e),
    })?;

    let header = Header::parse(&bytes)?;

    Ok(Self {
      source,
      header,
      next: HEADER_LEN,
      len,
    })
  }

  /// The file header.
  #[must_use]
  pub fn header(&self) -> &Header {
    &self.header
  }

  /// The total length of the input in bytes.
  #[must_use]
  pub fn len(&self) -> u64 {
    self.len
  }

  /// Whether the input holds no variables (it is no longer than the header).
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len <= HEADER_LEN
  }

  /// Starts again from the first variable: the next [`MatFile::next_variable`] returns it.
  pub fn rewind(&mut self) {
    self.next = HEADER_LEN;
  }

  /// The next top-level variable, or `None` at the end of the file.
  ///
  /// The variable borrows the file; dropping it without reading skips it.
  ///
  /// # Errors
  ///
  /// [`MatError::Io`] or [`MatError::Truncated`] if the element's headers cannot be read,
  /// [`MatError::Malformed`] if its tag, flags, dims or name are invalid, and [`MatError::Corrupt`] if a compressed
  /// element does not inflate.
  pub fn next_variable(&mut self) -> Result<Option<Variable<'_, R>>> {
    let offset = self.next;

    if offset >= self.len {
      return Ok(None);
    }

    let at = Location::file(offset);
    let io = |source: io::Error| MatError::from_io(source, at.clone());
    self.source.seek(SeekFrom::Start(offset)).map_err(io)?;

    let mut tag = [0; 8];
    self.source.read_exact(&mut tag).map_err(io)?;

    let order = self.header.order;
    let dtype = order.u32([tag[0], tag[1], tag[2], tag[3]]);
    let len = order.u32([tag[4], tag[5], tag[6], tag[7]]);

    let malformed = |kind| MatError::Malformed {
      kind,
      at: Box::new(at.clone()),
    };

    if dtype >> 16 != 0 {
      return Err(malformed(Malformed::BadTag { dtype, len }));
    }

    let data = offset + 8;
    let stored_len = u64::from(len);

    if data + stored_len > self.len {
      return Err(MatError::Truncated {
        at: Box::new(at.clone()),
      });
    }

    let compressed = match DataType::from_code(dtype) {
      Some(DataType::Matrix) => {
        self.next = data + stored_len.next_multiple_of(8);
        false
      }
      Some(DataType::Compressed) => {
        self.next = data + stored_len;
        true
      }
      _ => {
        return Err(malformed(Malformed::UnexpectedType {
          expected: "miMATRIX or miCOMPRESSED",
          found: dtype,
        }));
      }
    };

    let take = (&mut self.source).take(stored_len);

    let body = if compressed {
      Body::Zlib(ZlibDecoder::new(take), Duration::ZERO)
    } else {
      Body::Plain(take)
    };

    let mut stream = Stream::new(BufReader::with_capacity(STREAM_BUFFER, body), order, offset, compressed);

    // A compressed element holds one complete `miMATRIX` element, tag included.
    let end = if compressed {
      let tag = stream.read_tag(u64::MAX)?;

      if tag.dtype != DataType::Matrix.code() || tag.small.is_some() {
        return Err(stream.malformed(Malformed::UnexpectedType {
          expected: "miMATRIX",
          found: tag.dtype,
        }));
      }

      8 + u64::from(tag.len)
    } else {
      stored_len
    };

    let matrix = if end == stream.pos() {
      None
    } else {
      Some(stream.read_matrix_header(end, true)?)
    };

    stream.name = matrix.as_ref().map(|m| m.name.clone()).unwrap_or_default();

    let header = VariableHeader {
      name: stream.name.clone(),
      class: matrix.as_ref().map(|m| m.class),
      flags: matrix.as_ref().map(|m| m.flags).unwrap_or_default(),
      dims: matrix.as_ref().map_or_else(|| Dims::new(&[0, 0]), |m| m.dims.clone()),
      offset,
      stored_len,
      compressed,
    };

    Ok(Some(Variable {
      header,
      matrix,
      stream,
      end,
      data,
    }))
  }

  /// The first variable named `name`, searching from the start and skipping (without inflating) the ones before it;
  /// `None` if there is none.
  ///
  /// After it returns, [`MatFile::next_variable`] continues after the variable found (or at the end). After an error
  /// the position is unspecified; [`MatFile::rewind`] starts again.
  ///
  /// # Arguments
  ///
  /// * `name` - The variable's exact name (case-sensitive; a prefix does not match).
  ///
  /// # Errors
  ///
  /// As [`MatFile::next_variable`], for this variable or any before it.
  pub fn find(&mut self, name: &str) -> Result<Option<Variable<'_, R>>> {
    self.rewind();

    let offset = loop {
      match self.next_variable()? {
        None => return Ok(None),
        Some(variable) if variable.name() == name => break variable.header.offset,
        Some(_) => {}
      }
    };

    self.next = offset;

    self.next_variable()
  }

  /// The headers of every variable, without decoding any payload; afterwards the file is rewound, whether the
  /// listing succeeded or not.
  ///
  /// # Errors
  ///
  /// As [`MatFile::next_variable`], for any variable in the file.
  pub fn list(&mut self) -> Result<Vec<VariableHeader>> {
    self.rewind();

    let headers = self.headers();
    self.rewind();

    headers
  }

  /// The headers of every variable from the current position on (the body of [`MatFile::list`]).
  ///
  /// # Errors
  ///
  /// As [`MatFile::next_variable`], for any variable read.
  fn headers(&mut self) -> Result<Vec<VariableHeader>> {
    let mut headers = Vec::new();

    while let Some(variable) = self.next_variable()? {
      headers.push(variable.header.clone());
    }

    Ok(headers)
  }
}

/// A top-level element's data: the stored bytes, or the zlib stream inflating them and the time spent doing so.
enum Body<'a, R> {
  /// An `miMATRIX` element's bytes, limited to the element.
  Plain(io::Take<&'a mut R>),
  /// An `miCOMPRESSED` element's inflater, and the time spent in it so far.
  Zlib(ZlibDecoder<io::Take<&'a mut R>>, Duration),
}

impl<R: BufRead> Read for Body<'_, R> {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    match self {
      Self::Plain(take) => take.read(buf),
      // Reads arrive a buffer (256 KiB) or a large payload at a time, so the clock costs nothing measurable.
      Self::Zlib(zlib, spent) => {
        let started = Instant::now();
        let read = zlib.read(buf);
        *spent += started.elapsed();

        read
      }
    }
  }
}

/// The parser's stream over one top-level element's (inflated) data.
type BodyStream<'a, R> = Stream<BufReader<Body<'a, R>>>;

/// A top-level variable whose header has been read and whose payload has not.
///
/// It borrows its [`MatFile`]; dropping it unread skips it.
pub struct Variable<'a, R: BufRead> {
  /// What the variable is.
  header: VariableHeader,
  /// The matrix header, or `None` for a zero-byte `[]`; taken by the method that reads the payload.
  matrix: Option<MatrixHeader>,
  /// The element's data, positioned after the matrix header.
  stream: BodyStream<'a, R>,
  /// End of the matrix in the stream's coordinates.
  end: u64,
  /// File offset of the element's data.
  data: u64,
}

impl<'a, R: BufRead> Variable<'a, R> {
  /// The variable's header.
  #[must_use]
  pub fn header(&self) -> &VariableHeader {
    &self.header
  }

  /// The variable's name.
  #[must_use]
  pub fn name(&self) -> &str {
    &self.header.name
  }

  /// Decodes the whole value; a zero-byte `[]` is [`Value::Empty`].
  ///
  /// # Errors
  ///
  /// Any [`MatError`] the payload raises: truncated, corrupt or malformed data, an unsupported class
  /// ([`MatError::Unsupported`]), or nesting deeper than the reader allows.
  pub fn read(mut self) -> Result<Value> {
    match self.matrix.take() {
      None => Ok(Value::Empty),
      Some(matrix) => self.stream.read_matrix_body(matrix, self.end, 1),
    }
  }

  /// Streams a struct array one element at a time, so memory is bounded by one element.
  ///
  /// # Errors
  ///
  /// [`MatError::WrongClass`] if the variable is not a struct array; else as [`Variable::read`] for the
  /// field names.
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

  /// Bytes of the file consumed so far, and bytes of the element's (inflated) data parsed so far.
  #[must_use]
  pub fn position(&self) -> Position {
    Progress {
      data: self.data,
      stored_len: self.header.stored_len,
    }
    .position(&self.stream)
  }
}

/// How far a reader has got, for progress bars.
///
/// For a compressed element `input` counts compressed bytes the inflater has consumed, which runs ahead of `output`
/// (inflated bytes parsed) by up to the parser's 256 KiB read-ahead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
  /// Absolute file offset consumed (compressed input, for a compressed element).
  pub input: u64,
  /// Bytes of the element's (inflated) data parsed.
  pub output: u64,
}

/// What turns a stream's state into a [`Position`]: where the element's data starts and how long it is stored.
#[derive(Clone, Copy)]
struct Progress {
  /// File offset of the element's data (after its tag).
  data: u64,
  /// Bytes of the element after its tag, as stored.
  stored_len: u64,
}

impl Progress {
  /// The position of `stream`, an element starting at [`Progress::data`].
  fn position<R: BufRead>(self, stream: &BodyStream<'_, R>) -> Position {
    let input = match stream.get_ref().get_ref() {
      Body::Zlib(zlib, _) => zlib.total_in(),
      Body::Plain(take) => self.stored_len - take.limit(),
    };

    Position {
      input: self.data + input,
      output: stream.pos(),
    }
  }
}

/// One element of a struct array, with the array's field names.
#[derive(Debug, Clone, PartialEq, Eq)]
///
/// The field names are shared by every element of the array, so an element costs only its values.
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
  /// # Arguments
  ///
  /// * `field` - The field's exact name.
  #[must_use]
  pub fn get(&self, field: &str) -> Option<&Value> {
    self.values.get(self.fields.iter().position(|f| f == field)?)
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
  /// ```
  #[must_use]
  pub fn new(index: usize, fields: Arc<[String]>, values: Vec<Value>) -> Self {
    Self { index, fields, values }
  }
}

/// Streams the elements of a top-level struct array in linear (column-major) order.
///
/// After an error the reader yields nothing more: the stream position inside the element is unknown.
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
  /// As [`Variable::read`], for this element's values. After an error the reader stops: later calls
  /// return `Ok(None)`.
  pub fn next_element(&mut self) -> Result<Option<StructElement>> {
    if self.failed || self.next >= self.len {
      return Ok(None);
    }

    let index = self.next;
    let result = self.read_element(index);
    self.failed = result.is_err();
    self.next += 1;

    result.map(Some)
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
