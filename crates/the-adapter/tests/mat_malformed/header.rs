//! The header of a matrix: its array flags, dimensions and name.

use the_adapter::mat::{Data, DataType, Malformed, Numeric, Value};

use crate::common::open;
use crate::common::raw::{DOUBLE, dims, doubles, element, file, flags, matrix, name};
use crate::defect;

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
fn a_matrix_too_short_for_its_first_tag_overruns_its_parent() {
  let variable = element(DataType::Matrix.code(), &[0; 4]);

  assert_eq!(
    defect(variable),
    Malformed::ElementBeyondParent { len: 8, remaining: 4 }
  );
}
