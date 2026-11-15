//! The elements nested in a cell: what a child must be, and the trailing bytes and padding it may carry.

use the_adapter::mat::{Data, DataType, Malformed};

use crate::common::raw::{CELL, DOUBLE, dims, doubles, file, flags, matrix, name};
use crate::common::{open, read_first};
use crate::defect;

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
