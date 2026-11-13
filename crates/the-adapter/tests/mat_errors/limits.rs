//! Forged sizes.
//!
//! The bounds the reader puts on nesting, dimensions, child counts and struct arrays with no fields.

use the_adapter::mat::testing::{compressed_element, matrix_element, nested_cells, write_mat};
use the_adapter::mat::{ByteOrder, Cell, Dims, MAX_DEPTH, MAX_FIELDLESS_ELEMENTS, Malformed, Struct, Value};

use crate::common::{layouts, open, read_first};
use crate::{PLAIN, double, file_with};

#[test]
fn a_depth_bomb_stops_at_the_depth_limit_without_overflowing_the_stack() {
  for order in [ByteOrder::Little, ByteOrder::Big] {
    let bomb = nested_cells(100_000, order);

    for element in [bomb.clone(), compressed_element(&bomb, order).unwrap()] {
      let error = read_first(file_with(&element, order)).unwrap_err();

      assert_eq!(
        error.malformed(),
        Some(&Malformed::DepthExceeded { limit: MAX_DEPTH }),
        "{error}"
      );

      assert_eq!(error.location().unwrap().path, "{1}".repeat(MAX_DEPTH));
    }
  }
}

#[test]
fn nesting_up_to_the_limit_is_accepted() {
  let depth = u32::try_from(MAX_DEPTH).unwrap();
  assert!(read_first(file_with(&nested_cells(depth, ByteOrder::Little), ByteOrder::Little)).is_ok());

  assert!(
    read_first(file_with(
      &nested_cells(depth + 1, ByteOrder::Little),
      ByteOrder::Little
    ))
    .is_err()
  );
}

#[test]
fn dimensions_whose_product_overflows_are_rejected() {
  let value = Value::Cell(Cell {
    dims: Dims::new(&[i32::MAX as u32; 3]),
    items: vec![],
  });

  for options in layouts() {
    let error = read_first(write_mat(&[("v", &value)], options).unwrap()).unwrap_err();
    assert_eq!(error.malformed(), Some(&Malformed::DimsOverflow), "{error}");
  }
}

#[test]
fn negative_dimensions_are_rejected() {
  let value = Value::Cell(Cell {
    dims: Dims::new(&[1, u32::MAX]),
    items: vec![],
  });

  let error = read_first(write_mat(&[("v", &value)], PLAIN).unwrap()).unwrap_err();
  assert!(matches!(error.malformed(), Some(Malformed::BadDims(_))), "{error}");
}

#[test]
fn a_cell_claiming_more_children_than_its_bytes_hold_is_rejected_by_its_count_before_any_child_is_read() {
  let value = Value::Cell(Cell {
    dims: Dims::new(&[100_000, 100_000]),
    items: vec![],
  });

  let error = read_first(write_mat(&[("v", &value)], PLAIN).unwrap()).unwrap_err();

  // The whole claim (10^10 children of at least an 8-byte tag each) is refused against the 0 bytes left after the
  // header: flags (16), dims (16) and the small-element name (8). Reading a first child would report an 8-byte tag.
  assert_eq!(
    error.malformed(),
    Some(&Malformed::ElementBeyondParent {
      len: 8 * 100_000 * 100_000,
      remaining: 0
    }),
    "{error}"
  );

  assert_eq!(error.location().unwrap().offset, 40);
}

#[test]
fn an_element_longer_than_its_parent_is_rejected() {
  let value = Value::Cell(Cell {
    dims: Dims::row(2),
    items: vec![double([1, 1], &[1.0]), double([1, 2], &[1.0, 2.0])],
  });

  let mut element = matrix_element("v", &value, PLAIN).unwrap();
  // Shrink the outer matrix so its last child overruns it.
  let len = u32::from_le_bytes(element[4..8].try_into().unwrap()) - 16;
  element[4..8].copy_from_slice(&len.to_le_bytes());
  element.truncate(8 + len as usize);

  let error = read_first(file_with(&element, ByteOrder::Little)).unwrap_err();

  assert!(
    matches!(error.malformed(), Some(Malformed::ElementBeyondParent { .. })),
    "{error}"
  );

  assert_eq!(error.location().unwrap().path, "v{2}");
}

/// A struct array with no fields and more elements than any reader may walk.
fn fieldless_bomb() -> Value {
  // About 4.6e18 elements of nothing: no byte of the input bounds the count, so the reader must.
  Value::Struct(Struct {
    dims: Dims::new(&[i32::MAX as u32, i32::MAX as u32]),
    fields: vec![],
    values: vec![],
  })
}

#[test]
fn a_struct_array_with_no_fields_and_huge_dims_is_refused_at_once() {
  let nested = Value::Cell(Cell {
    dims: Dims::row(1),
    items: vec![fieldless_bomb()],
  });

  for options in layouts() {
    let bytes = write_mat(&[("v", &nested)], options).unwrap();
    let error = read_first(bytes).unwrap_err();

    assert!(
      matches!(error.malformed(), Some(Malformed::FieldlessStruct { .. })),
      "{error}"
    );

    // Streaming the top-level struct array is refused the same way, before any element is read.
    let bytes = write_mat(&[("v", &fieldless_bomb())], options).unwrap();
    let mut file = open(bytes).unwrap();

    let error = file
      .next_variable()
      .unwrap()
      .unwrap()
      .into_struct_array()
      .err()
      .unwrap();

    assert!(
      matches!(error.malformed(), Some(Malformed::FieldlessStruct { .. })),
      "{error}"
    );
  }
}

/// A `1 x n` struct array with no fields.
fn fieldless(n: u32) -> Value {
  Value::Struct(Struct {
    dims: Dims::row(n),
    fields: vec![],
    values: vec![],
  })
}

#[test]
fn a_struct_array_with_no_fields_may_have_exactly_the_limit_of_elements_and_no_more() {
  let limit = u32::try_from(MAX_FIELDLESS_ELEMENTS).unwrap();

  for options in layouts() {
    let at_limit = fieldless(limit);
    let bytes = write_mat(&[("v", &at_limit)], options).unwrap();

    assert_eq!(read_first(bytes.clone()).unwrap(), at_limit, "{options:?}");

    let mut file = open(bytes).unwrap();
    let mut reader = file.next_variable().unwrap().unwrap().into_struct_array().unwrap();

    assert_eq!(reader.len(), MAX_FIELDLESS_ELEMENTS);
    assert_eq!(reader.next_element().unwrap().unwrap().values(), []);

    let over = Malformed::FieldlessStruct {
      numel: u64::from(limit) + 1,
      limit: u64::from(limit),
    };

    let bytes = write_mat(&[("v", &fieldless(limit + 1))], options).unwrap();
    let error = read_first(bytes.clone()).unwrap_err();

    assert_eq!(error.malformed(), Some(&over), "{error}");

    let mut file = open(bytes).unwrap();

    let error = file
      .next_variable()
      .unwrap()
      .unwrap()
      .into_struct_array()
      .err()
      .unwrap();

    assert_eq!(error.malformed(), Some(&over), "{error}");
  }
}

/// `levels` nested `1x1` cells around a scalar double: the scalar sits `levels` levels below the outermost cell.
fn chain(levels: usize) -> Value {
  let mut value = double([1, 1], &[1.0]);

  for _ in 0..levels {
    value = Value::Cell(Cell {
      dims: Dims::row(1),
      items: vec![value],
    });
  }

  value
}

#[test]
fn a_streamed_struct_array_enforces_the_same_depth_limit_as_reading_it_whole() {
  // The struct is depth 1 and its field depth 2, so `chain(MAX_DEPTH - 2)` puts the scalar at exactly MAX_DEPTH.
  for (levels, accepted) in [(MAX_DEPTH - 2, true), (MAX_DEPTH - 1, false)] {
    let value = Value::Struct(Struct {
      dims: Dims::row(1),
      fields: vec!["deep".into()],
      values: vec![chain(levels)],
    });

    for options in layouts() {
      let bytes = write_mat(&[("s", &value)], options).unwrap();

      let whole = read_first(bytes.clone());
      let mut file = open(bytes).unwrap();
      let mut reader = file.next_variable().unwrap().unwrap().into_struct_array().unwrap();
      let streamed = reader.next_element().map(|element| element.unwrap().into_values());

      if accepted {
        assert_eq!(whole.unwrap(), value, "{options:?}");
        assert_eq!(streamed.unwrap(), [chain(levels)], "{options:?}");
      } else {
        for error in [whole.unwrap_err(), streamed.unwrap_err()] {
          assert_eq!(
            error.malformed(),
            Some(&Malformed::DepthExceeded { limit: MAX_DEPTH }),
            "{error}"
          );
        }
      }
    }
  }
}

#[test]
fn a_small_struct_array_with_no_fields_still_reads() {
  let value = Value::Struct(Struct {
    dims: Dims::row(3),
    fields: vec![],
    values: vec![],
  });

  for options in layouts() {
    assert_eq!(
      read_first(write_mat(&[("v", &value)], options).unwrap()).unwrap(),
      value
    );
  }
}
