//! Top-level elements, plain and compressed.
//!
//! Bad tags, data that ends early, a read that fails, and the location an error reports.

use the_adapter::mat::testing::{WriteOptions, compressed_element, write_mat};
use the_adapter::mat::{ByteOrder, Data, DataType, Dims, Malformed, MatError, Numeric, Value};

use crate::common::raw::{CELL, DOUBLE, dims, doubles, element, file, flags, matrix, name};
use crate::common::{open, read_first};

#[test]
fn a_top_level_tag_with_its_upper_half_set_is_a_bad_tag() {
  let mut variable = matrix(&[flags(DOUBLE, 0), dims(&[1, 1]), name("v"), doubles(&[1.0])]);
  variable[2] = 1;

  let error = open(file(&[variable])).unwrap().next_variable().err().unwrap();
  assert!(matches!(error.malformed(), Some(Malformed::BadTag { .. })), "{error}");
  assert_eq!(error.location().unwrap().element, 128);
}

#[test]
fn a_top_level_element_longer_than_the_file_is_truncated_before_any_read() {
  let mut variable = matrix(&[flags(DOUBLE, 0), dims(&[1, 1]), name("v"), doubles(&[1.0])]);
  variable[4..8].copy_from_slice(&1000_u32.to_le_bytes());

  let error = open(file(&[variable])).unwrap().next_variable().err().unwrap();
  assert!(matches!(error, MatError::Truncated { .. }), "{error}");
}

#[test]
fn a_compressed_element_must_hold_a_matrix() {
  let compressed = compressed_element(&doubles(&[1.0]), ByteOrder::Little).unwrap();
  let error = open(file(&[compressed])).unwrap().next_variable().err().unwrap();

  assert!(
    matches!(
      error.malformed(),
      Some(Malformed::UnexpectedType {
        expected: "miMATRIX",
        ..
      })
    ),
    "{error}"
  );

  assert!(error.location().unwrap().compressed);
}

#[test]
fn a_compressed_element_that_is_not_zlib_is_corrupt() {
  let mut bytes = element(DataType::Compressed.code(), &[0xFF; 32]);
  bytes.truncate(8 + 32);

  let error = open(file(&[bytes])).unwrap().next_variable().err().unwrap();
  assert!(matches!(error, MatError::Corrupt { .. }), "{error}");
}

#[test]
fn a_forged_payload_length_in_a_small_compressed_element_reads_as_truncated() {
  // The matrix claims 100 million doubles (800 MB) but its compressed element holds a few bytes. (That the reader
  // reserves only one 64 MiB chunk before running out is by construction; this test checks the error.)
  let count = 100_000_000_i32;
  let mut inner = matrix(&[flags(DOUBLE, 0), dims(&[1, count]), name("v"), doubles(&[1.0])]);
  let claimed = 8 * u32::try_from(count).unwrap();
  // The payload tag sits after the 8-byte matrix tag, flags (16), dims (16) and name (16).
  inner[56 + 4..56 + 8].copy_from_slice(&claimed.to_le_bytes());

  let total = u32::from_le_bytes(inner[4..8].try_into().unwrap()) + claimed;
  inner[4..8].copy_from_slice(&total.to_le_bytes());

  let error = read_first(file(&[compressed_element(&inner, ByteOrder::Little).unwrap()])).unwrap_err();

  assert!(matches!(error, MatError::Truncated { .. }), "{error}");
  assert_eq!(error.location().unwrap().path, "v");
}

/// A reader that fails with `kind` once `limit` bytes have been read.
struct Failing {
  inner: std::io::Cursor<Vec<u8>>,
  limit: u64,
  kind: std::io::ErrorKind,
}

impl std::io::Read for Failing {
  fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
    if self.inner.position() >= self.limit {
      return Err(self.kind.into());
    }

    let room = usize::try_from(self.limit - self.inner.position())
      .unwrap()
      .min(buf.len());

    self.inner.read(&mut buf[..room])
  }
}

impl std::io::Seek for Failing {
  fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
    self.inner.seek(to)
  }
}

#[test]
fn a_read_failure_inside_an_element_is_an_io_error_with_its_location_not_a_truncation() {
  let value = Value::Numeric(Numeric::new(Dims::row(4096), Data::F64(vec![1.5; 4096])));

  let options = WriteOptions {
    compress: false,
    ..WriteOptions::default()
  };

  let bytes = write_mat(&[("v", &value)], options).unwrap();

  let failing = Failing {
    inner: std::io::Cursor::new(bytes),
    limit: 1024,
    kind: std::io::ErrorKind::PermissionDenied,
  };

  let mut file = the_adapter::mat::MatFile::buffered(failing).unwrap();

  let error = file.next_variable().unwrap().unwrap().read().unwrap_err();

  let MatError::Io { at, source } = &error else {
    panic!("not an I/O error: {error}");
  };

  assert_eq!(source.kind(), std::io::ErrorKind::PermissionDenied);
  assert_eq!((at.element, at.path.as_str(), at.compressed), (128, "v", false));
  assert_eq!(error.location(), Some(&**at));
  assert_eq!(error.malformed(), None);
}

#[test]
fn a_location_names_the_top_level_when_it_has_no_path_and_the_inflated_offset_when_compressed() {
  let top = the_adapter::mat::Location::file(136);

  assert_eq!(
    top.to_string(),
    "at <top level> (byte 0 of the element at file byte 136)"
  );

  let inner = the_adapter::mat::Location {
    element: 128,
    offset: 40,
    compressed: true,
    path: "s(2).x".into(),
  };

  assert_eq!(
    inner.to_string(),
    "at s(2).x (byte 40 of the inflated element at file byte 128)"
  );
}

#[test]
fn a_compressed_element_whose_data_ends_inside_a_childs_trailing_bytes_is_truncated_at_the_end_of_its_data() {
  // A cell whose one item claims 8 trailing bytes past its payload that the inflated data never holds. Every length
  // around it is forged to match, so only the item's skip of those bytes can notice the input has run out.
  let forge = |bytes: &mut Vec<u8>, extra: u32| {
    let len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) + extra;
    bytes[4..8].copy_from_slice(&len.to_le_bytes());
  };

  let mut item = matrix(&[flags(DOUBLE, 0), dims(&[1, 1]), name(""), doubles(&[1.0])]);
  forge(&mut item, 8);

  let mut cell = matrix(&[flags(CELL, 0), dims(&[1, 1]), name("c"), item]);
  forge(&mut cell, 8);

  let inflated = cell.len() as u64;

  let error = read_first(file(&[compressed_element(&cell, ByteOrder::Little).unwrap()])).unwrap_err();

  assert!(matches!(error, MatError::Truncated { .. }), "{error}");

  let at = error.location().unwrap();
  assert_eq!((at.offset, at.compressed), (inflated, true));
  assert_eq!(at.path, "c{1}");
}
