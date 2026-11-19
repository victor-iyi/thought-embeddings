//! Any value the writer can encode reads back bit for bit.
//!
//! That holds in every layout, whole or streamed, however the input arrives.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use std::io::{BufReader, Cursor};

use common::{open, round_trip};
use proptest::prelude::*;
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{ByteOrder, MatFile, Value};
use the_adapter::testing::strategies::value;

/// Any layout the writer supports: either byte order, compressed or not, small elements or not.
fn layout() -> impl Strategy<Value = WriteOptions> {
  (any::<bool>(), any::<bool>(), any::<bool>()).prop_map(|(big, compress, small_elements)| WriteOptions {
    order: if big { ByteOrder::Big } else { ByteOrder::Little },
    compress,
    small_elements,
  })
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

  #[test]
  fn any_value_reads_back_exactly_as_written(value in value(), options in layout()) {
    prop_assert_eq!(round_trip(&value, options), value);
  }

  #[test]
  fn streamed_struct_elements_equal_the_whole_struct(value in value(), options in layout()) {
    if let Value::Struct(whole) = &value {
      let bytes = write_mat(&[("s", &value)], options).unwrap();
      let mut file = open(bytes).unwrap();
      let reader = file.next_variable().unwrap().unwrap().into_struct_array().unwrap();

      prop_assert_eq!(reader.fields(), &whole.fields[..]);

      let streamed: Vec<Vec<Value>> = reader.map(|e| e.unwrap().into_values()).collect();
      let expected: Vec<Vec<Value>> = whole.elements().map(<[Value]>::to_vec).collect();

      prop_assert_eq!(streamed, expected);
    }
  }

  // A file on disk reaches the inflater a megabyte at a time; here it arrives in pieces of a few bytes, so every
  // tag, payload and checksum is split across reads somewhere.
  #[test]
  fn any_value_reads_back_exactly_however_small_the_pieces_its_file_arrives_in(
    value in value(),
    options in layout(),
    piece in 1_usize..48,
  ) {
    let bytes = write_mat(&[("v", &value)], options).unwrap();
    let mut file = MatFile::from_reader(BufReader::with_capacity(piece, Cursor::new(&bytes[..]))).unwrap();
    let variable = file.next_variable().unwrap().unwrap();

    prop_assert!(variable.is_last());
    prop_assert_eq!(variable.read().unwrap(), value);
    prop_assert!(file.next_variable().unwrap().is_none());
  }
}
