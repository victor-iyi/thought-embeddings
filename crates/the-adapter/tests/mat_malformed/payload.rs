//! The payloads of a matrix: a struct's field names, numeric parts and char data.

use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{ByteOrder, Data, DataType, Dims, Malformed, Numeric, Value};

use crate::common::raw::{CHAR, DOUBLE, STRUCT, dims, element, file, flags, int32, matrix, name, record};
use crate::common::{open, read_first};
use crate::defect;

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
