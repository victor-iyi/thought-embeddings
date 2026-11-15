//! A compressed element is read to the end of its zlib stream, so its checksum is always verified.
//!
//! That holds however the input arrives. What may follow the matrix inside the stream is bounded.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use std::io::{BufReader, Cursor};

use common::raw;
use the_adapter::mat::testing::{WriteOptions, compressed_element, matrix_element, write_mat};
use the_adapter::mat::{ByteOrder, Data, Dims, Malformed, MatError, MatFile, Numeric, Struct, Value};

/// The layout of the inner matrix of the hand-built compressed elements.
const PLAIN: WriteOptions = WriteOptions {
  order: ByteOrder::Little,
  compress: false,
  small_elements: true,
};

/// The most inflated bytes the reader accepts after a matrix in its compressed element.
const TRAILING_LIMIT: usize = 1 << 20;

/// A `1 x n` struct array with one field `x`, element `i` holding the double `i`.
fn trials(n: u32) -> Value {
  Value::Struct(Struct {
    dims: Dims::row(n),
    fields: vec!["x".into()],
    values: (0..n)
      .map(|i| Value::Numeric(Numeric::new([1, 1], Data::F64(vec![f64::from(i)]))))
      .collect(),
  })
}

/// A file holding `value` in one compressed element whose stored checksum (the stream's last four bytes) is wrong.
fn with_wrong_checksum(value: &Value) -> Vec<u8> {
  let mut bytes = write_mat(&[("v", value)], WriteOptions::default()).unwrap();
  let last = bytes.len() - 1;
  bytes[last] ^= 0x01;

  bytes
}

/// A file holding `value` in one compressed element whose stream goes on for `extra` zero bytes after the matrix.
fn with_trailing_bytes(value: &Value, extra: usize) -> Vec<u8> {
  let mut inner = matrix_element("v", value, PLAIN).unwrap();
  inner.resize(inner.len() + extra, 0);

  raw::file(&[compressed_element(&inner, ByteOrder::Little).unwrap()])
}

/// Reads the first variable of `bytes` whole, the input arriving `piece` bytes at a time.
fn read_whole(bytes: &[u8], piece: usize) -> Result<Value, MatError> {
  let mut file = MatFile::from_reader(BufReader::with_capacity(piece, Cursor::new(bytes)))?;

  file.next_variable()?.unwrap().read()
}

/// Streams the first variable of `bytes`, a struct array, the input arriving `piece` bytes at a time.
///
/// Returns how many elements were handed over before the end or the error.
fn stream(bytes: &[u8], piece: usize) -> (usize, Result<(), MatError>) {
  let mut elements = 0;

  let mut run = || {
    let mut file = MatFile::from_reader(BufReader::with_capacity(piece, Cursor::new(bytes)))?;
    let mut reader = file.next_variable()?.unwrap().into_struct_array()?;

    while reader.next_element()?.is_some() {
      elements += 1;
    }

    assert!(reader.next_element()?.is_none(), "the reader stays exhausted");

    Ok(())
  };

  let result = run();

  (elements, result)
}

#[test]
fn a_wrong_checksum_is_corrupt_however_small_the_pieces_the_input_arrives_in() {
  let bytes = with_wrong_checksum(&trials(3));

  // In one-byte pieces the stream's last four bytes arrive long after its last data byte.
  for piece in [1, 16, 4096, 1 << 20] {
    let error = read_whole(&bytes, piece).unwrap_err();
    assert!(matches!(error, MatError::Corrupt { .. }), "{piece}: {error}");

    let (_, streamed) = stream(&bytes, piece);
    let error = streamed.unwrap_err();

    assert!(matches!(error, MatError::Corrupt { .. }), "{piece}: {error}");
  }
}

#[test]
fn a_struct_array_with_a_wrong_checksum_never_hands_over_its_last_element() {
  let bytes = with_wrong_checksum(&trials(3));
  let (elements, streamed) = stream(&bytes, 1);

  assert!(streamed.is_err());

  assert!(
    elements < 3,
    "{elements} elements were accepted from a stream that failed its checksum"
  );

  // The same array with its checksum intact hands over every element.
  let good = write_mat(&[("v", &trials(3))], WriteOptions::default()).unwrap();
  let (elements, streamed) = stream(&good, 1);

  assert!(streamed.is_ok());
  assert_eq!(elements, 3);
}

#[test]
fn an_empty_struct_array_with_a_wrong_checksum_is_refused_before_it_streams_nothing() {
  let bytes = with_wrong_checksum(&trials(0));
  let (elements, streamed) = stream(&bytes, 1);

  assert_eq!(elements, 0);
  assert!(matches!(streamed, Err(MatError::Corrupt { .. })), "{streamed:?}");
}

#[test]
fn a_zero_byte_variable_with_a_wrong_checksum_is_corrupt() {
  let bytes = with_wrong_checksum(&Value::Empty);
  let error = read_whole(&bytes, 1).unwrap_err();

  assert!(matches!(error, MatError::Corrupt { .. }), "{error}");
}

#[test]
fn a_stream_cut_before_its_checksum_is_truncated_not_accepted() {
  let inner = matrix_element("v", &trials(2), PLAIN).unwrap();
  let whole = compressed_element(&inner, ByteOrder::Little).unwrap();

  // Drop the stream's last four bytes (the checksum) and shorten the element's length to match.
  let stored = u32::try_from(whole.len() - 8 - 4).unwrap();
  let mut element = whole[..whole.len() - 4].to_vec();
  element[4..8].copy_from_slice(&stored.to_le_bytes());

  let bytes = raw::file(&[element]);

  for piece in [1, 1 << 20] {
    let error = read_whole(&bytes, piece).unwrap_err();
    assert!(matches!(error, MatError::Truncated { .. }), "{piece}: {error}");

    let (_, streamed) = stream(&bytes, piece);

    assert!(
      matches!(streamed, Err(MatError::Truncated { .. })),
      "{piece}: {streamed:?}"
    );
  }
}

#[test]
fn bytes_after_the_matrix_are_read_up_to_the_limit_and_refused_beyond_it() {
  let value = trials(2);

  for extra in [8, TRAILING_LIMIT] {
    let bytes = with_trailing_bytes(&value, extra);

    assert_eq!(
      read_whole(&bytes, 1 << 20).unwrap(),
      value,
      "{extra} bytes after the matrix"
    );

    assert_eq!(stream(&bytes, 1 << 20).0, 2);
  }

  let bytes = with_trailing_bytes(&value, TRAILING_LIMIT + 1);
  let error = read_whole(&bytes, 1 << 20).unwrap_err();

  assert_eq!(
    error.malformed(),
    Some(&Malformed::TrailingData {
      limit: TRAILING_LIMIT as u64
    }),
    "{error}"
  );

  assert_eq!(error.location().unwrap().path, "v");

  let (elements, streamed) = stream(&bytes, 1 << 20);

  assert_eq!(elements, 1, "the last element is withheld");
  assert!(streamed.unwrap_err().malformed().is_some());
}

#[test]
fn a_skipped_variable_is_not_inflated_to_check_it() {
  // Listing and finding step over variables without reading them, so a wrong checksum in a skipped one is not seen.
  let good = Value::Numeric(Numeric::new([1, 1], Data::F64(vec![7.0])));
  let big = Value::Numeric(Numeric::new([1, 100_000], Data::F64(vec![1.5; 100_000])));

  let mut bytes = write_mat(&[("big", &big)], WriteOptions::default()).unwrap();
  let last = bytes.len() - 1;
  bytes[last] ^= 0x01;

  let tail = write_mat(&[("good", &good)], WriteOptions::default()).unwrap();
  bytes.extend_from_slice(&tail[128..]);

  let mut file = MatFile::from_reader(BufReader::with_capacity(64, Cursor::new(&bytes[..]))).unwrap();

  assert_eq!(file.list().unwrap().len(), 2);
  assert_eq!(file.find("good").unwrap().unwrap().read().unwrap(), good);

  assert!(matches!(
    file.find("big").unwrap().unwrap().read(),
    Err(MatError::Corrupt { .. })
  ));
}
