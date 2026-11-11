//! The MAT reader turns every malformed or unsupported input into a typed error with its offset and path.

#![allow(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use common::{layouts, open, read_first};
use the_adapter::mat::testing::{WriteOptions, compressed_element, header, matrix_element, nested_cells, write_mat};
use the_adapter::mat::{
  ArrayClass, ByteOrder, Cell, Char, Data, Dims, MAX_DEPTH, MAX_FIELDLESS_ELEMENTS, Malformed, MatError, Numeric,
  Struct, Value,
};

const PLAIN: WriteOptions = WriteOptions {
  order: ByteOrder::Little,
  compress: false,
  small_elements: true,
};

fn double(dims: impl Into<Dims>, values: &[f64]) -> Value {
  Value::Numeric(Numeric::new(dims, Data::F64(values.to_vec())))
}

fn file_with(element: &[u8], order: ByteOrder) -> Vec<u8> {
  let mut bytes = header(order);
  bytes.extend_from_slice(element);

  bytes
}

// In a plain little-endian file the first variable's class byte is at 144 and its flag byte at 145.
const CLASS_BYTE: usize = 144;

#[test]
fn every_truncation_is_a_typed_error_never_a_panic() {
  let value = Value::Struct(Struct {
    dims: Dims::row(2),
    fields: vec!["a".into(), "b".into()],
    values: vec![
      double([1, 3], &[1.0, 2.0, 3.0]),
      Value::Char(Char::from_text("x")),
      Value::Empty,
      Value::Cell(Cell {
        dims: Dims::row(1),
        items: vec![double([1, 1], &[4.0])],
      }),
    ],
  });

  for options in layouts() {
    let bytes = write_mat(&[("v", &value)], options).unwrap();

    for cut in 0..bytes.len() {
      let error = read_first_or_none(bytes[..cut].to_vec());

      match error {
        Some(MatError::NotMat(_)) => assert!(cut < 128),
        Some(MatError::Truncated { .. } | MatError::Corrupt { .. } | MatError::Malformed { .. }) => {}
        None => assert_eq!(cut, 128, "a file of only a header holds no variable"),
        Some(other) => panic!("cut {cut}: unexpected {other}"),
      }
    }
  }
}

fn read_first_or_none(bytes: Vec<u8>) -> Option<MatError> {
  let mut file = match open(bytes) {
    Ok(file) => file,
    Err(error) => return Some(error),
  };

  match file.next_variable() {
    Ok(Some(variable)) => variable.read().err(),
    Ok(None) => None,
    Err(error) => Some(error),
  }
}

#[test]
fn truncation_inside_a_compressed_stream_is_reported_as_truncated_or_corrupt() {
  let value = double([1, 1000], &(0..1000).map(f64::from).collect::<Vec<_>>());
  let inner = matrix_element("v", &value, PLAIN).unwrap();
  // Compress only the first half of the element, so the stream ends cleanly but the matrix does not.
  let element = compressed_element(&inner[..inner.len() / 2], ByteOrder::Little).unwrap();
  let error = read_first(file_with(&element, ByteOrder::Little)).unwrap_err();

  assert!(
    matches!(error, MatError::Truncated { .. } | MatError::Corrupt { .. }),
    "{error}"
  );

  assert_eq!(error.location().unwrap().path, "v");
  assert!(error.location().unwrap().compressed);
}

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

#[test]
fn errors_name_the_matlab_path_of_the_bad_value() {
  let good = Value::Cell(Cell {
    dims: Dims::row(1),
    items: vec![double([1, 1], &[1.0])],
  });

  let bad = Value::Cell(Cell {
    dims: Dims::row(2),
    items: vec![double([1, 1], &[1.0]), double([2, 2], &[1.0])],
  });

  let words = |second: Value| {
    Value::Struct(Struct {
      dims: Dims::row(2),
      fields: vec!["samples".into()],
      values: vec![good.clone(), second],
    })
  };

  let sentences = Value::Struct(Struct {
    dims: Dims::row(3),
    fields: vec!["content".into(), "channel".into()],
    values: vec![
      Value::Char(Char::from_text("a")),
      words(good.clone()),
      Value::Char(Char::from_text("b")),
      words(good.clone()),
      Value::Char(Char::from_text("c")),
      words(bad),
    ],
  });

  for options in layouts() {
    let bytes = write_mat(&[("trials", &sentences)], options).unwrap();
    let error = read_first(bytes.clone()).unwrap_err();

    assert_eq!(error.location().unwrap().path, "trials(3).channel(2).samples{2}");
    assert!(error.to_string().contains("trials(3).channel(2).samples{2}"), "{error}");

    // The streaming reader yields the good elements, then the error, then nothing.
    let mut file = open(bytes).unwrap();

    let results: Vec<_> = file
      .next_variable()
      .unwrap()
      .unwrap()
      .into_struct_array()
      .unwrap()
      .collect();

    assert_eq!(results.len(), 3);
    assert!(results[0].is_ok() && results[1].is_ok());

    let error = results[2].as_ref().unwrap_err();
    assert_eq!(error.location().unwrap().path, "trials(3).channel(2).samples{2}");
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
fn a_top_level_element_of_the_wrong_type_is_rejected() {
  let mut bytes = header(ByteOrder::Little);
  bytes.extend_from_slice(&[3, 0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);

  let error = open(bytes).unwrap().next_variable().err().unwrap();

  assert!(
    matches!(error.malformed(), Some(Malformed::UnexpectedType { found: 3, .. })),
    "{error}"
  );
}

#[test]
fn a_small_element_claiming_more_than_four_bytes_is_a_bad_tag() {
  let mut bytes = write_mat(&[("v", &double([1, 1], &[1.0]))], PLAIN).unwrap();
  // The dims element follows the 16-byte flags element: make its tag a small element of 7 bytes.
  bytes[152..156].copy_from_slice(&(7_u32 << 16 | 5).to_le_bytes());

  let error = read_first(bytes).unwrap_err();

  assert!(
    matches!(error.malformed(), Some(Malformed::BadTag { len: 7, .. })),
    "{error}"
  );
}

#[test]
fn inputs_that_are_not_mat_v5_files_are_rejected() {
  assert!(matches!(open(vec![0; 10]), Err(MatError::NotMat(_))));
  assert!(matches!(open(vec![b'x'; 200]), Err(MatError::NotMat(_))));

  let mut v73 = header(ByteOrder::Little);
  v73[124..126].copy_from_slice(&0x0200_u16.to_le_bytes());

  assert!(matches!(open(v73), Err(MatError::NotMat(message)) if message.contains("0x0200")));
}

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
