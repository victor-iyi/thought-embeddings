//! The file as a whole.
//!
//! Input cut short, bad top-level tags, input that is not MAT v5, and the MATLAB path an error names.

use the_adapter::mat::testing::{compressed_element, header, matrix_element, write_mat};
use the_adapter::mat::{ByteOrder, Cell, Char, Dims, Malformed, MatError, Struct, Value};

use crate::common::{layouts, open, read_first};
use crate::{PLAIN, double, file_with};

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

/// The error of opening `bytes` and reading its first variable whole, or `None` if both succeed.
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
