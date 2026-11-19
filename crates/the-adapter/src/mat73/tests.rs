//! Tests of how much of a file the MAT v7.3 reader reads: each object's header once, the root group once.

use std::io::Cursor;

use super::testing::{WriteOptions, write_mat73};
use super::{Mat73Error, Mat73File};
use crate::mat::{Cell, Data, DataType, Dims, Logical, Numeric, Struct, Value};

/// A `1 x 1` double.
fn scalar(value: f64) -> Value {
  Value::Numeric(Numeric::new([1, 1], Data::F64(vec![value])))
}

/// A struct of `dims` with fields `a` to `e`, each element's fields holding its number.
fn five_fields(dims: Dims) -> Value {
  let fields: Vec<String> = ["a", "b", "c", "d", "e"].map(String::from).to_vec();
  let count = u32::try_from(dims.numel() * fields.len()).unwrap_or(0);
  let values = (0..count).map(|i| scalar(f64::from(i))).collect();

  Value::Struct(Struct { dims, fields, values })
}

/// `variables` written as a file, opened.
fn open(variables: &[(&str, &Value)]) -> Mat73File<Cursor<Vec<u8>>> {
  let bytes = write_mat73(variables, WriteOptions::default()).unwrap_or_else(|e| panic!("{e}"));

  Mat73File::open(Cursor::new(bytes)).unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn the_root_group_is_read_once_when_the_file_is_opened() {
  let (a, b) = (scalar(1.0), scalar(2.0));
  let mut file = open(&[("a", &a), ("b", &b)]);

  assert_eq!(file.h5.headers, 1, "opening reads the root group's header");

  // Listing and looking variables up reads nothing more.
  for _ in 0..3 {
    assert_eq!(file.list().ok(), Some(vec!["a".to_owned(), "b".to_owned()]));
    assert_eq!(file.variables().collect::<Vec<_>>(), ["a", "b"]);
    assert!(matches!(file.read("missing"), Ok(None)));
    assert!(matches!(file.struct_array("missing"), Ok(None)));
  }

  assert_eq!(file.h5.headers, 1);

  // Reading a variable reads its own header, not the root's again.
  assert_eq!(file.read("a").ok(), Some(Some(a)));
  assert_eq!(file.read("b").ok(), Some(Some(b)));
  assert_eq!(file.h5.headers, 3);
}

#[test]
fn every_object_of_a_one_by_one_struct_has_its_header_read_once() {
  let value = five_fields(Dims::row(1));

  // Read whole: the struct's group and its five fields.
  let mut file = open(&[("s", &value)]);

  assert_eq!(file.read("s").ok(), Some(Some(value.clone())));
  assert_eq!(file.h5.headers, 1 + 1 + 5);

  // Streamed as an array of one element: the same seven headers.
  let mut file = open(&[("s", &value)]);
  let mut array = file
    .struct_array("s")
    .unwrap_or_else(|e| panic!("{e}"))
    .unwrap_or_else(|| panic!("no s"));
  let element = array.next_element().unwrap_or_else(|e| panic!("{e}"));

  assert_eq!(element.map(|e| e.into_values().len()), Some(5));
  assert!(matches!(array.next_element(), Ok(None)));
  assert_eq!(file.h5.headers, 1 + 1 + 5);
}

#[test]
fn a_struct_array_reads_each_field_list_and_each_value_once() {
  let value = five_fields(Dims::row(3));
  let mut file = open(&[("s", &value)]);

  // The group, five lists of references, and three values under each.
  assert_eq!(file.read("s").ok(), Some(Some(value)));
  assert_eq!(file.h5.headers, 1 + 1 + 5 + 5 * 3);
}

#[test]
fn the_shared_empty_value_has_its_header_read_once_however_many_values_refer_to_it() {
  let value = Value::Cell(Cell {
    dims: Dims::row(40),
    items: vec![Value::Empty; 40],
  });

  let mut file = open(&[("c", &value)]);
  let budget = file.budget;

  assert_eq!(file.read("c").ok(), Some(Some(value.clone())));
  assert_eq!(
    file.h5.headers,
    1 + 1 + 1,
    "the root, the cell and the one empty object"
  );

  // Every reference is still a value counted against the file's budget.
  assert_eq!(budget - file.budget, 1 + 40);

  // A second read of the same file knows the empty object from its first reference on.
  assert_eq!(file.read("c").ok(), Some(Some(value)));
  assert_eq!(file.h5.headers, 3 + 1);
  assert_eq!(budget - file.budget, 2 * (1 + 40));
}

#[test]
fn a_variable_that_is_the_empty_value_itself_still_reads_as_empty() {
  let mut file = open(&[("e", &Value::Empty), ("f", &Value::Empty)]);

  assert_eq!(file.read("e").ok(), Some(Some(Value::Empty)));
  assert_eq!(file.read("f").ok(), Some(Some(Value::Empty)));
  assert_eq!(file.read("e").ok(), Some(Some(Value::Empty)));
  assert_eq!(file.h5.headers, 1 + 1, "both names lead to one object, read once");
}

#[test]
fn a_logical_holding_a_byte_other_than_zero_or_one_is_refused_as_the_v5_reader_refuses_it() {
  let flags = vec![true, false, true, true, false, true, false, false, true];
  let value = Value::Logical(Logical {
    dims: Dims::row(9),
    storage: DataType::UInt8,
    data: flags,
  });

  let bytes = write_mat73(&[("l", &value)], WriteOptions::default()).unwrap_or_else(|e| panic!("{e}"));

  // The unpatched file reads back as written.
  let mut file = Mat73File::open(Cursor::new(bytes.clone())).unwrap_or_else(|e| panic!("{e}"));

  assert_eq!(file.read("l").ok(), Some(Some(value)));

  // The nine stored bytes, found by their pattern, with the third turned into a 2.
  let stored = [1_u8, 0, 1, 1, 0, 1, 0, 0, 1];
  let at = bytes
    .windows(stored.len())
    .position(|window| window == stored)
    .unwrap_or_else(|| panic!("the logical's bytes are in the file"));
  let mut patched = bytes;

  patched[at + 2] = 2;

  let mut file = Mat73File::open(Cursor::new(patched)).unwrap_or_else(|e| panic!("{e}"));

  assert!(
    matches!(file.read("l"), Err(Mat73Error::Malformed { what, .. }) if what.contains("other than 0 or 1")),
    "a stored 2 is not silently true"
  );
}
