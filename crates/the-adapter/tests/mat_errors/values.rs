//! Values a class or a payload cannot hold.
//!
//! Unsupported and unknown classes, lossy storage, bad logicals and bad text.

use the_adapter::mat::testing::write_mat;
use the_adapter::mat::{ArrayClass, Char, Data, Dims, Malformed, MatError, Numeric, Value};

use crate::common::{layouts, open, read_first};
use crate::{PLAIN, double};

// In a plain little-endian file the first variable's class byte is at 144 and its flag byte at 145.
/// The file offset of the class byte of the first variable in a plain file.
const CLASS_BYTE: usize = 144;

#[test]
fn a_payload_whose_count_disagrees_with_the_dimensions_is_rejected() {
  for options in layouts() {
    let error = read_first(write_mat(&[("v", &double([1, 3], &[1.0, 2.0]))], options).unwrap()).unwrap_err();

    assert_eq!(
      error.malformed(),
      Some(&Malformed::LengthMismatch { expected: 3, found: 2 }),
      "{error}"
    );
  }
}

#[test]
fn unsupported_classes_are_typed_errors_but_their_headers_still_read() {
  for class in [
    ArrayClass::Object,
    ArrayClass::Sparse,
    ArrayClass::Function,
    ArrayClass::Opaque,
  ] {
    let mut bytes = write_mat(&[("v", &double([1, 1], &[1.0])), ("w", &double([1, 1], &[2.0]))], PLAIN).unwrap();
    bytes[CLASS_BYTE] = class.code();

    let mut file = open(bytes).unwrap();
    let variable = file.next_variable().unwrap().unwrap();

    assert_eq!(variable.header().class, Some(class));

    let error = variable.read().unwrap_err();

    assert!(
      matches!(&error, MatError::Unsupported { class: c, .. } if *c == class),
      "{error}"
    );

    // The next variable is unaffected.
    assert_eq!(
      file.next_variable().unwrap().unwrap().read().unwrap(),
      double([1, 1], &[2.0])
    );
  }
}

#[test]
fn an_unknown_class_code_is_rejected() {
  let mut bytes = write_mat(&[("v", &double([1, 1], &[1.0]))], PLAIN).unwrap();
  bytes[CLASS_BYTE] = 99;

  let error = open(bytes).unwrap().next_variable().err().unwrap();
  assert_eq!(error.malformed(), Some(&Malformed::UnknownClass(99)));
}

#[test]
fn a_narrow_storage_value_its_class_cannot_hold_is_rejected() {
  let value = Value::Numeric(Numeric::new(Dims::row(1), Data::U8(vec![200])));
  let mut bytes = write_mat(&[("v", &value)], PLAIN).unwrap();
  // Relabel the uint8 array as int8: 200 does not fit.
  bytes[CLASS_BYTE] = 8;

  let error = read_first(bytes).unwrap_err();

  assert!(
    matches!(error.malformed(), Some(Malformed::LossyStorage { .. })),
    "{error}"
  );
}

#[test]
fn a_logical_holding_a_value_other_than_zero_or_one_is_rejected() {
  let value = Value::Numeric(Numeric::new(Dims::row(2), Data::U8(vec![1, 2])));
  let mut bytes = write_mat(&[("v", &value)], PLAIN).unwrap();
  bytes[CLASS_BYTE + 1] = 0x02;

  assert_eq!(read_first(bytes).unwrap_err().malformed(), Some(&Malformed::BadLogical));
}

#[test]
fn invalid_utf8_in_a_char_payload_is_an_error_not_a_replacement() {
  let value = Value::Char(Char::from_text("ab?c"));
  let mut bytes = write_mat(&[("v", &value)], PLAIN).unwrap();
  let at = bytes.windows(4).rposition(|w| w == b"ab?c").unwrap() + 2;
  bytes[at] = 0xFF;

  let error = read_first(bytes).unwrap_err();
  assert_eq!(error.malformed(), Some(&Malformed::BadText("UTF-8")), "{error}");
}

#[test]
fn a_char_payload_must_fill_its_dims_exactly() {
  // Dims say 1 x 5, but the UTF-8 payload decodes to four code units.
  let value = Value::Char(Char {
    dims: Dims::row(5),
    storage: the_adapter::mat::DataType::Utf8,
    units: "abcd".encode_utf16().collect(),
  });

  for options in layouts() {
    let error = read_first(write_mat(&[("v", &value)], options).unwrap()).unwrap_err();

    assert_eq!(
      error.malformed(),
      Some(&Malformed::LengthMismatch { expected: 5, found: 4 }),
      "{error}"
    );
  }
}
