//! A MAT file is navigated variable by variable: opened from disk or memory, listed, searched, rewound and streamed,
//! with progress that only moves forward.

#![allow(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use std::fs::File;
use std::time::Duration;

use common::{layouts, open};
use the_adapter::mat::testing::{WriteOptions, header, write_mat};
use the_adapter::mat::{
  ByteOrder, Char, Data, Dims, HEADER_LEN, Header, MatError, MatFile, Numeric, Struct, StructArrayReader, Value,
};

fn double(values: &[f64]) -> Value {
  Value::Numeric(Numeric::new(
    Dims::row(u32::try_from(values.len()).unwrap()),
    Data::F64(values.to_vec()),
  ))
}

fn text(s: &str) -> Value {
  Value::Char(Char::from_text(s))
}

/// A `1 x n` struct array with fields `id` (its index) and `samples` (`width` doubles).
fn trials(n: u32, width: usize) -> Value {
  let mut values = Vec::new();

  for i in 0..n {
    values.push(double(&[f64::from(i)]));
    values.push(double(&vec![f64::from(i); width]));
  }

  Value::Struct(Struct {
    dims: Dims::row(n),
    fields: vec!["id".into(), "samples".into()],
    values,
  })
}

#[test]
fn a_file_on_disk_opens_by_path_and_by_buffered_reader_alike() {
  let dir = tempfile::tempdir().unwrap();
  let path = dir.path().join("a.mat");
  let value = trials(3, 4);

  std::fs::write(
    &path,
    write_mat(&[("trials", &value)], WriteOptions::default()).unwrap(),
  )
  .unwrap();

  let mut by_path = MatFile::open(&path).unwrap();
  let mut buffered = MatFile::buffered(File::open(&path).unwrap()).unwrap();

  assert_eq!(by_path.len(), std::fs::metadata(&path).unwrap().len());
  assert_eq!(by_path.header(), buffered.header());
  assert_eq!(by_path.find("trials").unwrap().unwrap().read().unwrap(), value);
  assert_eq!(buffered.find("trials").unwrap().unwrap().read().unwrap(), value);
}

#[test]
fn opening_a_missing_file_names_the_path() {
  let dir = tempfile::tempdir().unwrap();
  let path = dir.path().join("absent.mat");

  let error = MatFile::open(&path).err().unwrap();

  assert!(
    matches!(&error, MatError::Open { path: p, .. } if *p == path),
    "{error}"
  );

  assert!(error.to_string().contains("absent.mat"));
  assert!(error.location().is_none());
}

#[test]
fn a_file_of_only_a_header_is_empty_and_has_no_variables() {
  for order in [ByteOrder::Little, ByteOrder::Big] {
    let mut file = open(header(order)).unwrap();
    assert!(file.is_empty());
    assert_eq!(file.len(), HEADER_LEN);
    assert!(file.next_variable().unwrap().is_none());
    assert_eq!(file.list().unwrap(), []);
    assert!(file.find("anything").unwrap().is_none());
  }

  let mut one = open(write_mat(&[("x", &double(&[1.0]))], WriteOptions::default()).unwrap()).unwrap();
  assert!(!one.is_empty());
  assert!(one.next_variable().unwrap().is_some());
}

#[test]
fn a_header_must_carry_an_endian_indicator_and_text() {
  let good: [u8; 128] = header(ByteOrder::Little).try_into().unwrap();
  assert_eq!(Header::parse(&good).unwrap().order, ByteOrder::Little);

  let mut no_indicator = good;
  no_indicator[126..].copy_from_slice(b"XX");

  assert!(matches!(Header::parse(&no_indicator), Err(MatError::NotMat(m)) if m.contains("endian")));

  // MAT v4 files start with a binary header holding zeros.
  let mut v4 = good;
  v4[..4].copy_from_slice(&[0, 0, 0, 0]);

  assert!(matches!(Header::parse(&v4), Err(MatError::NotMat(m)) if m.contains("v4")));

  // A zero anywhere in the first word marks a v4 file; one later in the text does not.
  for at in 0..4 {
    let mut zero = good;
    zero[at] = 0;

    assert!(
      matches!(Header::parse(&zero), Err(MatError::NotMat(m)) if m.contains("v4")),
      "a zero at byte {at}"
    );
  }

  let mut later = good;
  later[4] = 0;

  assert!(Header::parse(&later).is_ok(), "a zero at byte 4 is still a v5 header");

  let mut big_v73 = good;
  big_v73[124..].copy_from_slice(&[0x02, 0x00, b'M', b'I']);

  assert!(matches!(Header::parse(&big_v73), Err(MatError::NotMat(m)) if m.contains("0x0200")));
}

#[test]
fn header_text_keeps_its_words_and_drops_trailing_padding() {
  let mut bytes: [u8; 128] = header(ByteOrder::Little).try_into().unwrap();
  bytes[..116].fill(b' ');
  bytes[..9].copy_from_slice(b"MATLAB 5.");
  bytes[20] = b'x';
  bytes[100..116].fill(0);
  bytes[116..124].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);

  let parsed = Header::parse(&bytes).unwrap();

  assert_eq!(parsed.text, format!("MATLAB 5.{}x", " ".repeat(11)));
  assert_eq!(parsed.subsystem_offset, [1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn find_returns_the_first_match_and_reading_continues_after_it() {
  for options in layouts() {
    let bytes = write_mat(
      &[
        ("a", &double(&[1.0])),
        ("b", &text("b")),
        ("a", &double(&[2.0])),
        ("c", &double(&[3.0])),
      ],
      options,
    )
    .unwrap();

    let mut file = open(bytes).unwrap();

    assert_eq!(file.find("a").unwrap().unwrap().read().unwrap(), double(&[1.0]));
    assert_eq!(file.next_variable().unwrap().unwrap().name(), "b");
    assert_eq!(file.find("c").unwrap().unwrap().read().unwrap(), double(&[3.0]));
    assert!(file.next_variable().unwrap().is_none(), "c is the last variable");
    // `find` searches from the start whatever was read before.
    assert_eq!(file.find("b").unwrap().unwrap().read().unwrap(), text("b"));
    assert!(file.find("missing").unwrap().is_none());

    assert!(
      file.next_variable().unwrap().is_none(),
      "a failed search leaves the file at its end"
    );
  }
}

#[test]
fn list_reports_every_header_and_leaves_the_file_rewound() {
  for options in layouts() {
    let bytes = write_mat(
      &[("a", &double(&[1.0, 2.0])), ("t", &trials(2, 3)), ("e", &Value::Empty)],
      options,
    )
    .unwrap();

    let len = bytes.len() as u64;
    let mut file = open(bytes).unwrap();
    file.next_variable().unwrap();

    let headers = file.list().unwrap();

    let names: Vec<&str> = headers.iter().map(|h| h.name.as_str()).collect();
    assert_eq!(names, ["a", "t", ""]);
    assert_eq!(headers[0].dims, Dims::row(2));
    assert_eq!(headers[1].class.map(the_adapter::mat::ArrayClass::name), Some("struct"));
    assert_eq!(headers[2].class, None);
    assert_eq!(headers[2].dims, Dims::new(&[0, 0]));
    assert!(headers.iter().all(|h| h.compressed == options.compress));
    assert_eq!(headers[0].offset, HEADER_LEN);

    assert!(
      headers
        .windows(2)
        .all(|w| w[0].offset + 8 + w[0].stored_len <= w[1].offset)
    );

    assert!(headers[2].offset + 8 + headers[2].stored_len <= len);

    assert_eq!(
      file.next_variable().unwrap().unwrap().name(),
      "a",
      "the file is rewound"
    );
  }
}

/// A top-level element of type `dtype` holding `payload`, in byte order `order`.
fn raw_element(order: ByteOrder, dtype: u32, payload: &[u8]) -> Vec<u8> {
  let word = |v: u32| match order {
    ByteOrder::Little => v.to_le_bytes(),
    ByteOrder::Big => v.to_be_bytes(),
  };

  let mut bytes = word(dtype).to_vec();
  bytes.extend_from_slice(&word(u32::try_from(payload.len()).unwrap()));
  bytes.extend_from_slice(payload);

  bytes
}

#[test]
fn list_leaves_the_file_rewound_even_when_a_variable_fails() {
  let matrix = the_adapter::mat::DataType::Matrix.code();
  let double_code = the_adapter::mat::DataType::Double.code();

  for order in [ByteOrder::Little, ByteOrder::Big] {
    let options = WriteOptions {
      order,
      ..WriteOptions::default()
    };

    // An miMATRIX whose first subelement is a double, not its array flags: the failure comes after the reader has
    // already moved past the element.
    let bad_flags = raw_element(order, matrix, &raw_element(order, double_code, &[0; 8]));
    // A top-level element of a type no variable has: the failure comes before the reader moves past it.
    let bad_type = raw_element(order, double_code, &[0; 8]);

    for bad in [bad_flags, bad_type] {
      let mut bytes = write_mat(&[("a", &double(&[1.0]))], options).unwrap();
      bytes.extend_from_slice(&bad);

      let mut file = open(bytes).unwrap();

      let error = file.list().unwrap_err();

      assert!(error.malformed().is_some(), "{error}");

      let first = file.next_variable().unwrap().unwrap();
      assert_eq!(first.name(), "a", "the file is rewound after the error");
    }
  }
}

#[test]
fn find_matches_the_whole_name_never_a_prefix() {
  for options in layouts() {
    let bytes = write_mat(
      &[
        ("ab", &double(&[1.0])),
        ("a", &double(&[2.0])),
        ("abc", &double(&[3.0])),
      ],
      options,
    )
    .unwrap();

    let mut file = open(bytes).unwrap();

    assert_eq!(file.find("a").unwrap().unwrap().read().unwrap(), double(&[2.0]));
    assert_eq!(file.find("ab").unwrap().unwrap().read().unwrap(), double(&[1.0]));
    assert!(file.find("abcd").unwrap().is_none(), "a longer name is not a match");
    assert!(file.find("A").unwrap().is_none(), "names are case-sensitive");
  }
}

#[test]
fn only_a_struct_array_streams_and_a_zero_byte_variable_is_reported_as_empty() {
  let bytes = write_mat(&[("e", &Value::Empty), ("c", &text("abc"))], WriteOptions::default()).unwrap();
  let mut file = open(bytes).unwrap();

  for found in ["empty", "char"] {
    let error = file
      .next_variable()
      .unwrap()
      .unwrap()
      .into_struct_array()
      .err()
      .unwrap();

    assert!(
      matches!(&error, MatError::WrongClass { expected: "struct", found: f, .. } if *f == found),
      "{error}"
    );

    assert!(error.location().is_none());
  }
}

fn collect(reader: &mut StructArrayReader<'_, impl std::io::BufRead>) -> Vec<Vec<Value>> {
  let mut elements = Vec::new();

  while let Some(element) = reader.next_element().unwrap() {
    elements.push(element.into_values());
  }

  elements
}

#[test]
fn a_struct_array_reader_reports_its_shape_and_counts_down_what_is_left() {
  for options in layouts() {
    let bytes = write_mat(&[("t", &trials(4, 2))], options).unwrap();
    let mut file = open(bytes).unwrap();
    let mut reader = file.next_variable().unwrap().unwrap().into_struct_array().unwrap();

    assert_eq!(reader.header().name, "t");
    assert_eq!(reader.fields(), ["id", "samples"]);
    assert_eq!((reader.len(), reader.is_empty()), (4, false));
    assert_eq!(reader.size_hint(), (0, Some(4)));

    let first = reader.next().unwrap().unwrap();
    assert_eq!(first.index(), 0);
    assert_eq!(first.fields(), ["id", "samples"]);

    let pairs: Vec<(&str, &Value)> = first.iter().collect();
    assert_eq!(pairs, [("id", &double(&[0.0])), ("samples", &double(&[0.0, 0.0]))]);
    assert_eq!(first.get("missing"), None);
    assert_eq!(reader.size_hint(), (0, Some(3)));

    let rest = collect(&mut reader);
    assert_eq!(rest.len(), 3);
    assert_eq!(rest[2][0], double(&[3.0]));
    assert_eq!(reader.size_hint(), (0, Some(0)));
    assert!(reader.next().is_none(), "the reader stays exhausted");
  }
}

#[test]
fn an_empty_struct_array_streams_nothing() {
  for options in layouts() {
    let bytes = write_mat(&[("t", &trials(0, 1))], options).unwrap();
    let mut file = open(bytes).unwrap();
    let mut reader = file.next_variable().unwrap().unwrap().into_struct_array().unwrap();

    assert!(reader.is_empty());
    assert_eq!(reader.fields(), ["id", "samples"]);
    assert!(reader.next_element().unwrap().is_none());
  }
}

#[test]
fn a_one_by_one_struct_array_names_its_fields_without_an_index_in_errors() {
  let bad = Value::Struct(Struct {
    dims: Dims::row(1),
    fields: vec!["x".into()],
    values: vec![Value::Numeric(Numeric::new([1, 3], Data::F64(vec![1.0])))],
  });

  let bytes = write_mat(&[("s", &bad)], WriteOptions::default()).unwrap();
  let mut file = open(bytes).unwrap();

  let error = file
    .next_variable()
    .unwrap()
    .unwrap()
    .into_struct_array()
    .unwrap()
    .next()
    .unwrap()
    .unwrap_err();

  assert_eq!(error.location().unwrap().path, "s.x");
}

#[test]
fn a_failed_struct_array_reader_reports_nothing_left() {
  let bad = Value::Struct(Struct {
    dims: Dims::row(3),
    fields: vec!["x".into()],
    values: vec![
      double(&[1.0]),
      Value::Numeric(Numeric::new([1, 3], Data::F64(vec![1.0]))),
      double(&[3.0]),
    ],
  });

  let bytes = write_mat(&[("s", &bad)], WriteOptions::default()).unwrap();
  let mut file = open(bytes).unwrap();
  let mut reader = file.next_variable().unwrap().unwrap().into_struct_array().unwrap();

  assert!(reader.next().unwrap().is_ok());
  assert!(reader.next().unwrap().is_err());

  assert_eq!(reader.size_hint(), (0, Some(0)));
  assert!(reader.next_element().unwrap().is_none());
}

#[test]
fn positions_only_move_forward_and_end_within_the_element() {
  // 6 elements of 160 kB each span several fills of the reader's 256 KiB buffer, so the input position moves.
  for options in layouts() {
    let bytes = write_mat(&[("pad", &double(&[0.0])), ("t", &trials(6, 20_000))], options).unwrap();
    let len = bytes.len() as u64;
    let mut file = open(bytes).unwrap();
    let mut variable = file.next_variable().unwrap().unwrap();

    while variable.name() != "t" {
      drop(variable);
      variable = file.next_variable().unwrap().unwrap();
    }

    let header = variable.header().clone();
    let start = variable.position();

    // The element's data starts after its tag; the matrix header has been parsed already.
    assert!(start.input >= header.offset + 8 && start.output > 0, "{options:?}");

    let mut reader = variable.into_struct_array().unwrap();
    let mut last = reader.position();

    while reader.next_element().unwrap().is_some() {
      let now = reader.position();
      assert!(now.input >= last.input && now.output > last.output, "{options:?}");

      last = now;
    }

    assert!(last.input <= header.offset + 8 + header.stored_len && last.input <= len);

    if !options.compress {
      assert_eq!(
        last.output, header.stored_len,
        "a plain element is parsed to its last byte"
      );

      assert_eq!(reader.inflate_time(), Duration::ZERO);
    }
  }
}

#[test]
fn inflating_takes_measurable_time_only_for_a_compressed_element() {
  let bytes = write_mat(&[("t", &trials(8, 20_000))], WriteOptions::default()).unwrap();
  let mut file = open(bytes).unwrap();
  let mut reader = file.next_variable().unwrap().unwrap().into_struct_array().unwrap();
  let before = reader.inflate_time();

  collect(&mut reader);

  assert!(
    reader.inflate_time() > before,
    "{:?} -> {:?}",
    before,
    reader.inflate_time()
  );
}
