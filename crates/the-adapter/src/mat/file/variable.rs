//! One top-level variable: its data, stored or inflated as it is read, and how far a reader has got in it.

use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom};
use std::time::{Duration, Instant};

use flate2::bufread::ZlibDecoder;

use super::STREAM_BUFFER;
use super::header::VariableHeader;
use crate::mat::error::{Location, Malformed, MatError, Result};
use crate::mat::parse::MatrixHeader;
use crate::mat::stream::Stream;
use crate::mat::types::{ByteOrder, DataType, Dims};
use crate::mat::value::Value;

/// A top-level element's data: the stored bytes, or the zlib stream inflating them and the time spent doing so.
pub(super) enum Body<'a, R> {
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
pub(super) type BodyStream<'a, R> = Stream<BufReader<Body<'a, R>>>;

/// A top-level variable whose header has been read and whose payload has not.
///
/// It borrows its [`MatFile`]; dropping it unread skips it.
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::mat::testing::{WriteOptions, write_mat};
/// use the_adapter::mat::{Char, MatFile, Value};
///
/// let text = Value::Char(Char::from_text("hi"));
/// let bytes = write_mat(&[("note", &text)], WriteOptions::default())?;
///
/// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
/// let variable = file.next_variable()?.expect("the file holds one variable");
/// assert_eq!(variable.name(), "note");
/// assert!(variable.is_last());
/// assert_eq!(variable.read()?, text);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// [`MatFile`]: crate::mat::MatFile
pub struct Variable<'a, R: BufRead> {
  /// What the variable is.
  pub(super) header: VariableHeader,
  /// The matrix header, or `None` for a zero-byte `[]`; taken by the method that reads the payload.
  pub(super) matrix: Option<MatrixHeader>,
  /// The element's data, positioned after the matrix header.
  pub(super) stream: BodyStream<'a, R>,
  /// End of the matrix in the stream's coordinates.
  pub(super) end: u64,
  /// File offset of the element's data.
  pub(super) data: u64,
  /// Whether no element follows this one in the file.
  last: bool,
}

/// Moves `source` to file offset `offset`, keeping what it has buffered when the target lies inside its buffer.
///
/// A plain seek makes a buffered reader drop its buffer and read it again from the file, even when the target is
/// the very next byte.
fn seek_to<R: Seek>(source: &mut R, offset: u64) -> io::Result<()> {
  let here = source.stream_position()?;

  match (i64::try_from(offset), i64::try_from(here)) {
    (Ok(to), Ok(from)) => source.seek_relative(to - from),
    _ => source.seek(SeekFrom::Start(offset)).map(drop),
  }
}

impl<'a, R: BufRead + Seek> Variable<'a, R> {
  /// Reads the headers of the top-level element whose tag is at `*next`, and moves `*next` past the element.
  ///
  /// # Arguments
  ///
  /// * `source` - The file; the variable keeps it until it is dropped or gives it back ([`Variable::into_source`]).
  /// * `next` - The file offset of the element's tag (below `len`); set to the offset of the tag after it as soon as
  ///   the element's length is known, so a variable whose headers then fail to parse is still stepped over.
  ///
  /// # Errors
  ///
  /// As [`MatFile::next_variable`](crate::mat::MatFile::next_variable).
  pub(super) fn open(source: &'a mut R, order: ByteOrder, next: &mut u64, len: u64) -> Result<Self> {
    let offset = *next;
    let at = Location::file(offset);
    let io = |source: io::Error| MatError::from_io(source, at.clone());
    seek_to(source, offset).map_err(io)?;

    let mut tag = [0; 8];
    source.read_exact(&mut tag).map_err(io)?;

    let dtype = order.u32([tag[0], tag[1], tag[2], tag[3]]);
    let stored = order.u32([tag[4], tag[5], tag[6], tag[7]]);

    let malformed = |kind| MatError::Malformed {
      kind,
      at: Box::new(at.clone()),
    };

    if dtype >> 16 != 0 {
      return Err(malformed(Malformed::BadTag { dtype, len: stored }));
    }

    let data = offset + 8;
    let stored_len = u64::from(stored);

    if data + stored_len > len {
      return Err(MatError::Truncated {
        at: Box::new(at.clone()),
      });
    }

    let compressed = match DataType::from_code(dtype) {
      Some(DataType::Matrix) => {
        *next = data + stored_len.next_multiple_of(8);
        false
      }
      Some(DataType::Compressed) => {
        *next = data + stored_len;
        true
      }
      _ => {
        return Err(malformed(Malformed::UnexpectedType {
          expected: "miMATRIX or miCOMPRESSED",
          found: dtype,
        }));
      }
    };

    let last = *next >= len;
    let take = source.take(stored_len);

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

    Ok(Self {
      header,
      matrix,
      stream,
      end,
      data,
      last,
    })
  }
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

  /// Whether this is the file's last variable: no element follows it.
  ///
  /// A reader that wants a file to hold one variable and nothing else checks the name and this, and has opened the
  /// file's only variable once.
  #[must_use]
  pub fn is_last(&self) -> bool {
    self.last
  }

  /// Decodes the whole value; a zero-byte `[]` is [`Value::Empty`].
  ///
  /// A compressed variable is read to the end of its zlib stream, so its checksum is verified before the value is
  /// returned.
  ///
  /// # Errors
  ///
  /// Any [`MatError`] the payload raises: truncated, corrupt or malformed data, an unsupported class
  /// ([`MatError::Unsupported`]), or nesting deeper than the reader allows. [`MatError::Corrupt`] also if a
  /// compressed variable's checksum does not match its data, and [`Malformed::TrailingData`] if its stream goes on
  /// long after the matrix.
  pub fn read(mut self) -> Result<Value> {
    let value = match self.matrix.take() {
      None => Value::Empty,
      Some(matrix) => self.stream.read_matrix_body(matrix, self.end, 1)?,
    };

    self.stream.expect_end()?;

    Ok(value)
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

  /// Gives the file back, unread past whatever the headers needed, so the next variable can be opened from it.
  pub(super) fn into_source(self) -> &'a mut R {
    match self.stream.into_inner().into_inner() {
      Body::Plain(take) => take.into_inner(),
      Body::Zlib(zlib, _) => zlib.into_inner().into_inner(),
    }
  }
}

/// How far a reader has got, for progress bars.
///
/// For a compressed element `input` counts compressed bytes the inflater has consumed, which runs ahead of `output`
/// (inflated bytes parsed) by up to the parser's 256 KiB read-ahead.
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::mat::testing::{WriteOptions, write_mat};
/// use the_adapter::mat::{Data, HEADER_LEN, MatFile, Numeric, Value};
///
/// let one = Value::Numeric(Numeric::new([1, 1], Data::F64(vec![1.0])));
/// let bytes = write_mat(&[("a", &one)], WriteOptions::default())?;
/// let len = bytes.len() as u64;
///
/// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
/// let variable = file.next_variable()?.expect("the file holds one variable");
/// let position = variable.position();
/// // The element's data starts after the file header and the element's 8-byte tag.
/// assert!(position.input > HEADER_LEN + 8 && position.input <= len);
/// assert!(position.output > 0, "the matrix header has been parsed");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
  /// Absolute file offset consumed (compressed input, for a compressed element).
  pub input: u64,
  /// Bytes of the element's (inflated) data parsed.
  pub output: u64,
}

/// What turns a stream's state into a [`Position`]: where the element's data starts and how long it is stored.
#[derive(Clone, Copy)]
pub(super) struct Progress {
  /// File offset of the element's data (after its tag).
  pub(super) data: u64,
  /// Bytes of the element after its tag, as stored.
  pub(super) stored_len: u64,
}

impl Progress {
  /// The position of `stream`, an element starting at [`Progress::data`].
  pub(super) fn position<R: BufRead>(self, stream: &BodyStream<'_, R>) -> Position {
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
