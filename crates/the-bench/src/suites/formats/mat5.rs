//! MAT v5: one compressed variable, inflated only, parsed as a stream, and parsed whole.
//!
//! MATLAB stores each variable as one zlib stream, and inflating that stream is most of what any parse must do.
//! `mat5/inflate-only` does nothing else, through buffers of the reader's own sizes. Read the two parses against it:
//! a parse that takes about as long has little left to gain outside zlib.
//!
//! The peak heap column shows what streaming buys: the streamed parse holds one struct element at a time, the whole
//! parse holds the whole tree.

use std::fs::File;
use std::io::{BufReader, Read as _, Seek as _, SeekFrom};
use std::path::Path;

use flate2::bufread::ZlibDecoder;
use the::adapter::mat::testing::{WriteOptions, write_mat};
use the::adapter::mat::{ArrayClass, ByteOrder, DataType, Header, MatFile, Value};

use super::{Census, Shape, VARIABLE, Written, content, same_numbers};
use crate::error::{BenchError, check, io};
use crate::scratch::Scratch;
use crate::suite::Suite;
use crate::suites::lazily;

// The sizes the MAT v5 reader gives the same two buffers, so the file is inflated the way the parse inflates it.
/// The read buffer on the file.
const FILE_BUFFER: usize = 1 << 20;

/// The buffer over the inflated stream.
const STREAM_BUFFER: usize = 256 << 10;

/// The MAT v5 file and what inflating it gives.
struct Mat5 {
  /// The file.
  file: Written,
  /// Bytes its compressed elements inflate to.
  inflated: u64,
}

/// The MAT v5 benchmarks: `mat5/*`.
pub(super) fn benchmarks(suite: &mut Suite, shape: Shape) -> Result<(), BenchError> {
  // One file for the three benchmarks, written by whichever runs first.
  let mut written = None;

  suite.bench("mat5/inflate-only", |b| {
    let scratch = b.scratch();
    let mat = lazily(&mut written, || write(scratch, shape))?;

    b.throughput_bytes(mat.file.census.bytes);

    b.try_iter(|| {
      let (inflated, elements) = inflate(&mat.file.path)?;

      check(
        inflated == mat.inflated && elements == 1,
        "the one variable is inflated",
      )?;

      Ok(inflated)
    })
  })?;

  suite.bench("mat5/parse/streamed", |b| {
    let scratch = b.scratch();
    let mat = lazily(&mut written, || write(scratch, shape))?;

    b.throughput_bytes(mat.file.census.bytes);

    b.try_iter(|| {
      let census = stream(&mat.file.path)?;
      check(census == mat.file.census, "every number written is decoded")?;

      Ok(census)
    })
  })?;

  suite.bench("mat5/parse/whole", |b| {
    let scratch = b.scratch();
    let mat = lazily(&mut written, || write(scratch, shape))?;

    b.throughput_bytes(mat.file.census.bytes);

    b.try_iter(|| {
      let census = whole(&mat.file.path)?;
      check(census == mat.file.census, "every number written is decoded")?;

      Ok(census)
    })
  })?;

  if let Some(mat) = &written {
    suite.note(format!(
      "{} It inflates to {}.",
      mat.file.note("mat5"),
      crate::table::bytes(mat.inflated)
    ));
  }

  Ok(())
}

/// Writes the content as a MAT v5 file laid out as MATLAB lays one out: little-endian, one compressed variable.
fn write(scratch: &Scratch, shape: Shape) -> Result<Mat5, BenchError> {
  let content = content(shape);
  let bytes = write_mat(&[(VARIABLE, &content)], WriteOptions::default()).map_err(BenchError::other)?;
  let file = Written::new(scratch, "content.mat", &bytes, Census::of(&content))?;

  // The file's bytes are on disk now; free them before the file is read back.
  drop(bytes);

  let (inflated, elements) = inflate(&file.path)?;
  check(elements == 1, "the file holds one compressed variable")?;

  let read = match MatFile::open(&file.path)?.next_variable()? {
    Some(variable) => variable.read()?,
    None => Value::Empty,
  };

  check(same_numbers(&read, &content), "the file reads back the numbers written")?;

  Ok(Mat5 { file, inflated })
}

/// Parses every variable of the file, a struct array one element at a time.
fn stream(path: &Path) -> Result<Census, BenchError> {
  let mut file = MatFile::open(path)?;
  let mut census = Census::default();

  while let Some(variable) = file.next_variable()? {
    if variable.header().class == Some(ArrayClass::Struct) {
      let mut elements = variable.into_struct_array()?;

      while let Some(element) = elements.next_element()? {
        census.element(element.values());
      }
    } else {
      census.variable(&variable.read()?);
    }
  }

  Ok(census)
}

/// Parses every variable of the file into one value each.
fn whole(path: &Path) -> Result<Census, BenchError> {
  let mut file = MatFile::open(path)?;
  let mut census = Census::default();

  while let Some(variable) = file.next_variable()? {
    census.variable(&variable.read()?);
  }

  Ok(census)
}

/// Inflates every compressed element of the file to nowhere; returns the inflated bytes and how many elements held
/// them.
fn inflate(path: &Path) -> Result<(u64, u64), BenchError> {
  let file = File::open(path).map_err(io(path))?;
  let len = file.metadata().map_err(io(path))?.len();
  let mut source = BufReader::with_capacity(FILE_BUFFER, file);

  let mut header = [0; 128];
  source.read_exact(&mut header).map_err(io(path))?;

  let order = Header::parse(&header)?.order;

  inflate_elements(&mut source, header.len() as u64, len, order).map_err(io(path))
}

/// Walks the top-level elements in `source` from offset `first` to `len`, inflating the compressed ones to nowhere.
fn inflate_elements(
  source: &mut BufReader<File>,
  first: u64,
  len: u64,
  order: ByteOrder,
) -> std::io::Result<(u64, u64)> {
  let (mut offset, mut inflated, mut elements) = (first, 0, 0);

  while offset < len {
    source.seek(SeekFrom::Start(offset))?;

    // An element's tag: its type, then the bytes that follow.
    let mut tag = [0; 8];
    source.read_exact(&mut tag)?;

    let [type_0, type_1, type_2, type_3, size_0, size_1, size_2, size_3] = tag;
    let compressed = order.u32([type_0, type_1, type_2, type_3]) == DataType::Compressed.code();
    let size = u64::from(order.u32([size_0, size_1, size_2, size_3]));

    if compressed {
      let stored = source.by_ref().take(size);
      let mut zlib = BufReader::with_capacity(STREAM_BUFFER, ZlibDecoder::new(stored));

      inflated += std::io::copy(&mut zlib, &mut std::io::sink())?;
      elements += 1;
    }

    // A plain element is padded to 8 bytes; a compressed one is not.
    offset += 8 + if compressed { size } else { size.next_multiple_of(8) };
  }

  Ok((inflated, elements))
}
