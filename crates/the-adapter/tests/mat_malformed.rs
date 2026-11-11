//! Hand-built elements: every structural rule the reader enforces is refused with its own typed error, and the
//! bytes the format allows but rarely sees (trailing bytes, huge payloads) read correctly.

#![allow(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use common::{open, read_first};
use the_adapter::mat::testing::{WriteOptions, compressed_element, header, write_mat};
use the_adapter::mat::{ByteOrder, Data, DataType, Dims, Malformed, MatError, Numeric, Value};

// Little-endian building blocks, so each test spells out exactly the bytes it means.

/// A normal data element: tag, payload, zero padding to 8 bytes.
fn element(dtype: u32, payload: &[u8]) -> Vec<u8> {
  let mut bytes = dtype.to_le_bytes().to_vec();
  bytes.extend_from_slice(&u32::try_from(payload.len()).unwrap().to_le_bytes());
  bytes.extend_from_slice(payload);
  bytes.resize(bytes.len().next_multiple_of(8), 0);

  bytes
}

/// The array-flags subelement of a class with a flag byte.
fn flags(class: u8, flag_byte: u8) -> Vec<u8> {
  element(DataType::UInt32.code(), &[class, flag_byte, 0, 0, 0, 0, 0, 0])
}

/// A dimensions subelement.
fn dims(values: &[i32]) -> Vec<u8> {
  element(
    DataType::Int32.code(),
    &values.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<_>>(),
  )
}

/// An array-name subelement.
fn name(text: &str) -> Vec<u8> {
  element(DataType::Int8.code(), text.as_bytes())
}

/// An `miMATRIX` element holding `parts`, in order.
fn matrix(parts: &[Vec<u8>]) -> Vec<u8> {
  element(DataType::Matrix.code(), &parts.concat())
}

/// A `double` payload.
fn doubles(values: &[f64]) -> Vec<u8> {
  element(
    DataType::Double.code(),
    &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(),
  )
}

/// A little-endian file holding `elements`.
fn file(elements: &[Vec<u8>]) -> Vec<u8> {
  let mut bytes = header(ByteOrder::Little);

  for element in elements {
    bytes.extend_from_slice(element);
  }

  bytes
}

const DOUBLE: u8 = 6;
const CELL: u8 = 1;
const STRUCT: u8 = 2;
const CHAR: u8 = 4;

/// The defect a file whose only variable is `variable` is refused with, wherever the reader finds it.
fn defect(variable: Vec<u8>) -> Malformed {
  let error = match open(file(&[variable])).unwrap().next_variable() {
    Ok(Some(variable)) => variable.read().unwrap_err(),
    Ok(None) => panic!("no variable"),
    Err(error) => error,
  };

  error
    .malformed()
    .cloned()
    .unwrap_or_else(|| panic!("not malformed: {error}"))
}

#[test]
fn a_matrix_must_open_with_eight_bytes_of_uint32_array_flags() {
  let wrong_type = matrix(&[
    element(DataType::Int32.code(), &[6, 0, 0, 0, 0, 0, 0, 0]),
    dims(&[1, 1]),
    name("v"),
  ]);

  assert_eq!(
    defect(wrong_type),
    Malformed::UnexpectedType {
      expected: "8-byte miUINT32 array flags",
      found: DataType::Int32.code()
    }
  );

  let wrong_length = matrix(&[
    element(DataType::UInt32.code(), &[6, 0, 0, 0]),
    dims(&[1, 1]),
    name("v"),
  ]);

  assert!(matches!(defect(wrong_length), Malformed::UnexpectedType { .. }));
}

#[test]
fn a_matrix_needs_int32_dimensions_and_at_least_one_of_them() {
  let wrong_type = matrix(&[
    flags(DOUBLE, 0),
    element(DataType::UInt32.code(), &[1, 0, 0, 0, 1, 0, 0, 0]),
    name("v"),
  ]);

  assert_eq!(
    defect(wrong_type),
    Malformed::UnexpectedType {
      expected: "miINT32 dimensions",
      found: DataType::UInt32.code()
    }
  );

  assert_eq!(
    defect(matrix(&[flags(DOUBLE, 0), dims(&[]), name("v")])),
    Malformed::BadDims("no dimensions")
  );

  assert_eq!(
    defect(matrix(&[flags(DOUBLE, 0), dims(&[1, -2]), name("v")])),
    Malformed::BadDims("negative dimension")
  );
}

#[test]
fn a_matrix_name_must_be_int8_or_uint8_text() {
  let wrong = matrix(&[flags(DOUBLE, 0), dims(&[1, 1]), element(DataType::Int16.code(), b"vv")]);

  assert_eq!(
    defect(wrong),
    Malformed::UnexpectedType {
      expected: "miINT8 array name",
      found: DataType::Int16.code()
    }
  );

  let uint8_name = matrix(&[
    flags(DOUBLE, 0),
    dims(&[1, 1]),
    element(DataType::UInt8.code(), b"u8"),
    doubles(&[2.0]),
  ]);

  let mut file = open(file(&[uint8_name])).unwrap();
  let variable = file.next_variable().unwrap().unwrap();

  assert_eq!(variable.name(), "u8");

  assert_eq!(
    variable.read().unwrap(),
    Value::Numeric(Numeric::new([1, 1], Data::F64(vec![2.0])))
  );
}

/// A `1x1` struct named `s` whose field-name subelements are `width` and `names`, with one empty field value.
fn record(width: Vec<u8>, names: Vec<u8>) -> Vec<u8> {
  matrix(&[
    flags(STRUCT, 0),
    dims(&[1, 1]),
    name("s"),
    width,
    names,
    element(DataType::Matrix.code(), &[]),
  ])
}

fn int32(value: i32) -> Vec<u8> {
  element(DataType::Int32.code(), &value.to_le_bytes())
}

#[test]
fn struct_field_names_must_be_nul_padded_utf8_of_one_positive_width() {
  let names = |bytes: &[u8]| element(DataType::Int8.code(), bytes);

  let cases = [
    (
      record(int32(-1), names(b"a\0\0\0")),
      Malformed::BadFieldNames("negative length"),
    ),
    (record(int32(0), names(b"a")), Malformed::BadFieldNames("zero width")),
    (
      record(int32(3), names(b"abcd")),
      Malformed::BadFieldNames("length is not a multiple of the width"),
    ),
    (
      record(int32(4), names(b"\xFF\xFE\0\0")),
      Malformed::BadFieldNames("not UTF-8"),
    ),
    (
      record(element(DataType::UInt32.code(), &4_u32.to_le_bytes()), names(b"abc\0")),
      Malformed::UnexpectedType {
        expected: "miINT32 field-name length",
        found: DataType::UInt32.code(),
      },
    ),
    (
      record(int32(4), element(DataType::Int16.code(), b"abc\0")),
      Malformed::UnexpectedType {
        expected: "miINT8 field names",
        found: DataType::Int16.code(),
      },
    ),
  ];

  for (variable, expected) in cases {
    assert_eq!(defect(variable.clone()), expected);

    // Streaming the struct array reads the same field names and refuses them the same way.
    let mut file = open(file(&[variable])).unwrap();

    let error = file
      .next_variable()
      .unwrap()
      .unwrap()
      .into_struct_array()
      .err()
      .unwrap();

    assert_eq!(error.malformed(), Some(&expected));
  }
}

#[test]
fn a_field_name_is_cut_at_its_first_nul_and_a_full_width_name_needs_none() {
  let names = element(DataType::Int8.code(), b"ab\0x");
  let read = read_first(file(&[record(int32(4), names)])).unwrap();

  assert_eq!(read.as_struct().unwrap().fields, ["ab"]);

  let full = element(DataType::Int8.code(), b"abcd");
  let read = read_first(file(&[record(int32(4), full)])).unwrap();

  assert_eq!(read.as_struct().unwrap().fields, ["abcd"]);
}

#[test]
fn a_numeric_payload_must_have_a_numeric_storage_type() {
  let variable = matrix(&[
    flags(DOUBLE, 0),
    dims(&[1, 1]),
    name("v"),
    element(DataType::Utf8.code(), b"abcdefgh"),
  ]);

  assert_eq!(
    defect(variable),
    Malformed::UnexpectedType {
      expected: "a numeric storage type",
      found: DataType::Utf8.code()
    }
  );
}

#[test]
fn a_payload_that_is_not_a_whole_number_of_values_reports_its_byte_length() {
  let variable = matrix(&[
    flags(DOUBLE, 0),
    dims(&[1, 1]),
    name("v"),
    element(DataType::Double.code(), &[0; 12]),
  ]);

  assert_eq!(defect(variable), Malformed::LengthMismatch { expected: 1, found: 12 });
}

#[test]
fn a_char_payload_must_have_a_char_storage_type() {
  for code in [DataType::Double.code(), 8, 99] {
    let variable = matrix(&[flags(CHAR, 0), dims(&[1, 8]), name("c"), element(code, &[0; 8])]);

    assert_eq!(
      defect(variable),
      Malformed::UnexpectedType {
        expected: "a char storage type",
        found: code
      },
      "type {code}"
    );
  }
}

#[test]
fn a_utf32_char_payload_holding_a_surrogate_is_bad_text() {
  let points: Vec<u8> = [u32::from('a'), 0xD800].iter().flat_map(|p| p.to_le_bytes()).collect();

  let variable = matrix(&[
    flags(CHAR, 0),
    dims(&[1, 2]),
    name("c"),
    element(DataType::Utf32.code(), &points),
  ]);

  assert_eq!(defect(variable), Malformed::BadText("UTF-32"));
}

#[test]
fn a_cell_item_must_be_a_normal_matrix_element() {
  let not_matrix = matrix(&[flags(CELL, 0), dims(&[1, 1]), name("c"), doubles(&[1.0])]);

  assert_eq!(
    defect(not_matrix),
    Malformed::UnexpectedType {
      expected: "miMATRIX",
      found: DataType::Double.code()
    }
  );

  // A small-element tag cannot hold a matrix.
  let small_tag = (4_u32 << 16 | DataType::Matrix.code()).to_le_bytes();
  let mut packed = small_tag.to_vec();
  packed.extend_from_slice(&[0; 4]);

  let small = matrix(&[flags(CELL, 0), dims(&[1, 1]), name("c"), packed]);
  assert!(matches!(defect(small), Malformed::BadTag { len: 4, .. }));
}

#[test]
fn bytes_a_writer_left_after_a_payload_are_skipped_with_their_element() {
  // A cell item whose element is 8 bytes longer than its payload, then a second item that must still read.
  let mut padded = matrix(&[flags(DOUBLE, 0), dims(&[1, 1]), name(""), doubles(&[1.0])]);
  let len = u32::from_le_bytes(padded[4..8].try_into().unwrap()) + 8;
  padded[4..8].copy_from_slice(&len.to_le_bytes());
  padded.extend_from_slice(&[0xAB; 8]);

  let second = matrix(&[flags(DOUBLE, 0), dims(&[1, 1]), name(""), doubles(&[2.0])]);
  let cell = matrix(&[flags(CELL, 0), dims(&[1, 2]), name("c"), padded, second]);

  let read = read_first(file(&[cell])).unwrap();

  let items = &read.as_cell().unwrap().items;

  let values: Vec<f64> = items
    .iter()
    .map(|v| v.as_numeric().unwrap().real.as_f64().unwrap()[0])
    .collect();

  assert_eq!(values, [1.0, 2.0]);
}

#[test]
fn the_global_flag_is_reported_in_the_header_and_does_not_change_the_value() {
  let variable = matrix(&[flags(DOUBLE, 0x04), dims(&[1, 1]), name("g"), doubles(&[3.0])]);
  let mut file = open(file(&[variable])).unwrap();
  let variable = file.next_variable().unwrap().unwrap();

  assert!(variable.header().flags.global);
  assert!(!variable.header().flags.complex && !variable.header().flags.logical);

  assert_eq!(
    variable.read().unwrap(),
    Value::Numeric(Numeric::new([1, 1], Data::F64(vec![3.0])))
  );
}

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

#[test]
fn a_payload_larger_than_one_allocation_chunk_reads_back_exactly() {
  // 9 Mi doubles is 72 MiB, past the 64 MiB the reader allocates in one piece; big-endian also exercises the swap.
  let values: Vec<f64> = (0..9 << 20).map(f64::from).collect();
  let value = Value::Numeric(Numeric::new(Dims::row(9 << 20), Data::F64(values)));

  let options = WriteOptions {
    order: ByteOrder::Big,
    compress: false,
    small_elements: true,
  };

  let read = read_first(write_mat(&[("big", &value)], options).unwrap()).unwrap();

  assert_eq!(read, value);
}

#[test]
fn a_struct_with_zero_width_field_names_and_no_names_has_no_fields() {
  let variable = matrix(&[
    flags(STRUCT, 0),
    dims(&[1, 2]),
    name("s"),
    int32(0),
    element(DataType::Int8.code(), &[]),
  ]);

  let read = read_first(file(&[variable])).unwrap();

  let record = read.as_struct().unwrap();
  assert_eq!((record.len(), record.fields.len()), (2, 0));
}

#[test]
fn a_matrix_too_short_for_its_first_tag_overruns_its_parent() {
  let variable = element(DataType::Matrix.code(), &[0; 4]);

  assert_eq!(
    defect(variable),
    Malformed::ElementBeyondParent { len: 8, remaining: 4 }
  );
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

#[test]
fn a_child_whose_padding_its_parent_omits_still_reads_and_the_next_variable_is_found() {
  // An item with 4 trailing bytes (a 60-byte element), then the cell's end with no padding for it: the item's
  // padding would run past its parent, so it is clamped there. The cell's own top-level padding comes after it.
  let mut item = matrix(&[flags(DOUBLE, 0), dims(&[1, 1]), name(""), doubles(&[1.0])]);
  let len = u32::from_le_bytes(item[4..8].try_into().unwrap()) + 4;
  item[4..8].copy_from_slice(&len.to_le_bytes());
  item.extend_from_slice(&[0xAB; 4]);

  let content = [flags(CELL, 0), dims(&[1, 1]), name("c"), item].concat();
  assert_eq!(content.len() % 8, 4, "the cell's length is not a multiple of 8");

  let mut cell = DataType::Matrix.code().to_le_bytes().to_vec();
  cell.extend_from_slice(&u32::try_from(content.len()).unwrap().to_le_bytes());
  cell.extend_from_slice(&content);
  cell.extend_from_slice(&[0; 4]);

  let second = matrix(&[flags(DOUBLE, 0), dims(&[1, 1]), name("b"), doubles(&[2.0])]);
  let mut mat = open(file(&[cell, second])).unwrap();

  let first = mat.next_variable().unwrap().unwrap().read().unwrap();
  let next = mat.next_variable().unwrap().unwrap();

  let item = &first.as_cell().unwrap().items[0];
  assert_eq!(item.as_numeric().unwrap().real, Data::F64(vec![1.0]));
  assert_eq!(next.name(), "b");
  assert_eq!(next.read().unwrap().as_numeric().unwrap().real, Data::F64(vec![2.0]));
}
