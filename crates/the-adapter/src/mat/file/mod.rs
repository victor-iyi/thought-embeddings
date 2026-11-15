//! Opening a MAT v5 file and streaming its top-level variables.
//!
//! [`MatFile`] reads the 128-byte [`Header`], then one top-level element at a time: [`MatFile::next_variable`] reads a
//! variable's [`VariableHeader`] and hands back a [`Variable`] whose payload is decoded only when asked. A variable
//! dropped unread costs nothing more: the next one is found by seeking past it.

mod header;
mod struct_array;
mod variable;

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

pub use header::{Header, VariableHeader};
pub use struct_array::{StructArrayReader, StructElement};
pub use variable::{Position, Variable};

use super::error::{Location, MatError, Result};

/// Size in bytes of the header that opens every MAT v5 file; the first variable starts here.
pub const HEADER_LEN: u64 = 128;

// One large read buffer on the file keeps the inflater fed with few syscalls (a corpus file is up to 1.4 GB).
/// The size in bytes of the read buffer [`MatFile::open`] and [`MatFile::buffered`] put on the file (1 MiB).
///
/// # Examples
///
/// ```
/// assert_eq!(the_adapter::mat::FILE_BUFFER, 1 << 20);
/// ```
pub const FILE_BUFFER: usize = 1 << 20;

// The parser's buffer over the inflated stream: tags and small payloads are served from it; large payloads bypass it.
/// The size in bytes of the parser's buffer over an element's (inflated) data (256 KiB).
///
/// # Examples
///
/// ```
/// assert_eq!(the_adapter::mat::STREAM_BUFFER, 256 << 10);
/// ```
pub const STREAM_BUFFER: usize = 256 << 10;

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
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::testing::{WriteOptions, write_mat};
  /// use the_adapter::mat::{Char, MatError, MatFile, Value};
  ///
  /// let dir = tempfile::tempdir()?;
  /// let path = dir.path().join("note.mat");
  /// let note = Value::Char(Char::from_text("hello"));
  /// std::fs::write(&path, write_mat(&[("note", &note)], WriteOptions::default())?)?;
  ///
  /// let mut file = MatFile::open(&path)?;
  /// assert!(file.header().text.starts_with("MATLAB 5.0 MAT-file"));
  /// assert_eq!(file.find("note")?.expect("the file holds it").read()?, note);
  ///
  /// assert!(matches!(MatFile::open(dir.path().join("missing.mat")), Err(MatError::Open { .. })));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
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
  /// Reads the header from an unbuffered seekable source, such as a [`crate::Source`].
  ///
  /// The source is buffered as [`MatFile::open`] buffers a file.
  ///
  /// # Arguments
  ///
  /// * `source` - The whole MAT file, from its first byte; wrapped in a 1 MiB [`BufReader`] and owned by the result.
  ///   Pass `&mut source` to keep the source (to finish its fingerprint once the file is parsed, say).
  ///
  /// # Errors
  ///
  /// As [`MatFile::from_reader`].
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::Source;
  /// use the_adapter::mat::testing::{WriteOptions, write_mat};
  /// use the_adapter::mat::{Char, MatFile, Value};
  ///
  /// let dir = tempfile::tempdir()?;
  /// let path = dir.path().join("note.mat");
  /// let note = Value::Char(Char::from_text("hello"));
  /// std::fs::write(&path, write_mat(&[("note", &note)], WriteOptions::default())?)?;
  ///
  /// let mut source = Source::plain(&path)?;
  /// let mut file = MatFile::buffered(&mut source)?;
  /// assert_eq!(file.next_variable()?.expect("the file holds it").read()?, note);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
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
    if self.next >= self.len {
      return Ok(None);
    }

    Variable::open(&mut self.source, self.header.order, &mut self.next, self.len).map(Some)
  }

  /// The first variable named `name`, searching from the start and skipping (without inflating) the ones before it.
  ///
  /// `None` if there is none.
  ///
  /// The variable found is opened once: its headers are not read again to hand it back.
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
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::testing::{WriteOptions, write_mat};
  /// use the_adapter::mat::{Data, MatFile, Numeric, Value};
  ///
  /// let (one, two) = (
  ///   Value::Numeric(Numeric::new([1, 1], Data::F64(vec![1.0]))),
  ///   Value::Numeric(Numeric::new([1, 1], Data::F64(vec![2.0]))),
  /// );
  /// let bytes = write_mat(&[("a", &one), ("b", &two)], WriteOptions::default())?;
  ///
  /// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
  /// let found = file.find("b")?.expect("the file holds it");
  /// assert_eq!(found.read()?, two);
  /// assert!(file.find("c")?.is_none());
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn find(&mut self, name: &str) -> Result<Option<Variable<'_, R>>> {
    self.rewind();

    let order = self.header.order;
    let mut source = &mut self.source;

    // A variable takes the file while it is open; one that is not wanted hands it back for the next.
    while self.next < self.len {
      let variable = Variable::open(source, order, &mut self.next, self.len)?;

      if variable.name() == name {
        return Ok(Some(variable));
      }

      source = variable.into_source();
    }

    Ok(None)
  }

  /// Opens the first variable named `name` as a struct array to stream element by element.
  ///
  /// `None` if the file has no such variable.
  ///
  /// This is [`MatFile::find`] followed by [`Variable::into_struct_array`]: the usual way into a file whose data is
  /// one array of records.
  ///
  /// # Errors
  ///
  /// [`MatError::WrongClass`] if the variable is not a struct array; else as [`MatFile::find`] and
  /// [`Variable::into_struct_array`].
  ///
  /// # Examples
  ///
  /// ```
  /// use std::io::Cursor;
  ///
  /// use the_adapter::mat::testing::{WriteOptions, write_mat};
  /// use the_adapter::mat::{Char, Dims, MatError, MatFile, Struct, Value};
  ///
  /// let trials = Value::Struct(Struct {
  ///   dims: Dims::row(2),
  ///   fields: vec!["content".into()],
  ///   values: vec![Value::Char(Char::from_text("one")), Value::Char(Char::from_text("two"))],
  /// });
  /// let note = Value::Char(Char::from_text("not a struct"));
  /// let bytes = write_mat(&[("note", &note), ("trials", &trials)], WriteOptions::default())?;
  ///
  /// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
  /// let reader = file.struct_array("trials")?.expect("the file holds it");
  /// assert_eq!((reader.len(), reader.fields()), (2, &["content".to_owned()][..]));
  ///
  /// assert!(file.struct_array("missing")?.is_none());
  /// assert!(matches!(file.struct_array("note"), Err(MatError::WrongClass { .. })));
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn struct_array(&mut self, name: &str) -> Result<Option<StructArrayReader<'_, R>>> {
    self.find(name)?.map(Variable::into_struct_array).transpose()
  }

  /// The headers of every variable, without decoding any payload.
  ///
  /// Afterwards the file is rewound, whether the listing succeeded or not.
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
