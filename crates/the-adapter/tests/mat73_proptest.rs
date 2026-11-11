//! Any value a MAT v7.3 file can hold reads back as written, in every layout, whole or streamed; a cut file fails
//! with a typed error, never a panic.

#![allow(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod strategies;

use std::io::Cursor;

use proptest::prelude::*;
use strategies::value;
use the_adapter::mat::{Char, DataType, Logical, Numeric, Struct, Value};
use the_adapter::mat73::Mat73File;
use the_adapter::mat73::testing::{WriteOptions, write_mat73};

/// `value` as a v7.3 file holds it, or `None` if v7.3 cannot hold it: storage types become the class's own (a char
/// `miUINT16`), an empty struct array loses its fields, and complex values or field-less struct arrays of other than
/// one element have no v7.3 form this reader accepts.
fn as_v73(value: &Value) -> Option<Value> {
  Some(match value {
    Value::Empty => Value::Empty,
    Value::Numeric(n) if n.imag.is_some() => return None,
    Value::Numeric(n) => Value::Numeric(Numeric::new(n.dims.clone(), n.real.clone())),
    Value::Logical(l) => Value::Logical(Logical {
      storage: DataType::UInt8,
      ..l.clone()
    }),
    Value::Char(c) => Value::Char(Char {
      storage: DataType::UInt16,
      ..c.clone()
    }),
    Value::Cell(c) => Value::Cell(the_adapter::mat::Cell {
      dims: c.dims.clone(),
      items: c.items.iter().map(as_v73).collect::<Option<_>>()?,
    }),
    Value::Struct(s) if s.dims.numel() == 0 => Value::Struct(Struct {
      dims: s.dims.clone(),
      fields: Vec::new(),
      values: Vec::new(),
    }),
    Value::Struct(s) if s.fields.is_empty() && s.dims.numel() != 1 => return None,
    Value::Struct(s) => Value::Struct(Struct {
      dims: s.dims.clone(),
      fields: s.fields.clone(),
      values: s.values.iter().map(as_v73).collect::<Option<_>>()?,
    }),
  })
}

fn layout() -> impl Strategy<Value = WriteOptions> {
  (0_usize..64, any::<bool>(), 1_u64..5, 1_u64..5, any::<bool>()).prop_map(|(compact_up_to, chunked, a, b, shuffle)| {
    WriteOptions {
      compact_up_to,
      chunk: chunked.then_some([a, b]),
      shuffle,
    }
  })
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 512, ..ProptestConfig::default() })]

  #[test]
  fn any_value_reads_back_as_written(value in value(), options in layout()) {
    let Some(value) = as_v73(&value) else { return Ok(()) };
    let bytes = write_mat73(&[("v", &value)], options).unwrap();
    let mut file = Mat73File::open(Cursor::new(bytes.clone())).unwrap();
    prop_assert_eq!(file.list().unwrap(), ["v"]);
    prop_assert_eq!(file.read("v").unwrap(), Some(value.clone()));
    prop_assert_eq!(file.read("w").unwrap(), None);
    // Read out of order (nothing fingerprints the source), the values are the same.
    let mut unordered = Mat73File::open_with(Cursor::new(bytes), false).unwrap();
    prop_assert_eq!(unordered.read("v").unwrap(), Some(value));
  }

  #[test]
  fn streamed_struct_elements_equal_the_whole_struct(value in value(), options in layout()) {
    let Some(Value::Struct(whole)) = as_v73(&value) else { return Ok(()) };
    if whole.dims.numel() == 0 {
      return Ok(());
    }
    let bytes = write_mat73(&[("s", &Value::Struct(whole.clone()))], options).unwrap();
    let mut file = Mat73File::open(Cursor::new(bytes)).unwrap();
    let mut array = file.struct_array("s").unwrap().unwrap();
    prop_assert_eq!(array.fields(), &whole.fields[..]);
    prop_assert_eq!(array.dims(), &whole.dims);
    let mut streamed = Vec::new();
    while let Some(element) = array.next_element().unwrap() {
      prop_assert_eq!(element.index(), streamed.len());
      streamed.push(element.into_values());
    }
    let expected: Vec<Vec<Value>> = whole.elements().map(<[Value]>::to_vec).collect();
    prop_assert_eq!(streamed, expected);
  }

  #[test]
  fn a_cut_or_corrupted_file_is_an_error_not_a_panic(
    value in value(),
    cut in any::<prop::sample::Index>(),
    flip in any::<prop::sample::Index>(),
  ) {
    let Some(value) = as_v73(&value) else { return Ok(()) };
    let bytes = write_mat73(&[("v", &value)], WriteOptions::default()).unwrap();
    let cut_bytes = bytes[..cut.index(bytes.len())].to_vec();
    let mut flipped = bytes.clone();
    let at = 512 + flip.index(bytes.len() - 512);
    flipped[at] ^= 0x5a;
    for bytes in [cut_bytes, flipped] {
      if let Ok(mut file) = Mat73File::open(Cursor::new(bytes)) {
        let _ = file.read("v");
      }
    }
  }
}

#[test]
fn a_v5_file_is_not_a_v73_file() {
  use the_adapter::mat::testing::write_mat;

  let bytes = write_mat(
    &[("v", &Value::Empty)],
    the_adapter::mat::testing::WriteOptions::default(),
  )
  .unwrap();

  assert!(Mat73File::open(Cursor::new(bytes)).is_err());
}

#[test]
fn a_non_struct_variable_cannot_be_streamed_as_a_struct_array() {
  let bytes = write_mat73(&[("v", &Value::Char(Char::from_text("x")))], WriteOptions::default()).unwrap();
  let mut file = Mat73File::open(Cursor::new(bytes)).unwrap();

  let Err(error) = file.struct_array("v") else {
    panic!("a char streamed as a struct")
  };

  assert!(error.to_string().contains("at v"), "{error}");
}

/// A source that counts bytes as the engine's fingerprint does: only while reads extend an in-order prefix.
struct InOrder {
  /// The bytes.
  inner: Cursor<Vec<u8>>,
  /// Bytes `[0, hashed)` were read in order.
  hashed: u64,
  /// The furthest byte any read reached.
  reached: u64,
}

impl std::io::Read for InOrder {
  fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
    let at = self.inner.position();
    let n = self.inner.read(buf)?;

    if at <= self.hashed {
      self.hashed = self.hashed.max(at + n as u64);
    }

    self.reached = self.reached.max(at + n as u64);

    Ok(n)
  }
}

impl std::io::Seek for InOrder {
  fn seek(&mut self, to: std::io::SeekFrom) -> std::io::Result<u64> {
    self.inner.seek(to)
  }
}

#[test]
fn a_streamed_parse_reads_every_byte_it_reaches_in_order_so_the_fingerprint_needs_no_second_pass() {
  use the_adapter::mat::{Data, Dims, Numeric};

  // Many referenced objects scattered after the root, as MATLAB's `#refs#` are.
  let samples = |seed: u32| {
    Value::Numeric(Numeric::new(
      [105, 30],
      Data::F64((0..3150).map(|v| f64::from(v + seed)).collect()),
    ))
  };

  let value = Value::Struct(Struct {
    dims: Dims::row(20),
    fields: vec!["content".into(), "rawData".into()],
    values: (0..20)
      .flat_map(|i| [Value::Char(Char::from_text("a sentence")), samples(i)])
      .collect(),
  });

  let bytes = write_mat73(&[("sentenceData", &value)], WriteOptions::default()).unwrap();
  let len = bytes.len() as u64;

  let mut source = InOrder {
    inner: Cursor::new(bytes),
    hashed: 0,
    reached: 0,
  };

  {
    let mut file = Mat73File::open_with(&mut source, true).unwrap();
    let mut array = file.struct_array("sentenceData").unwrap().unwrap();

    while array.next_element().unwrap().is_some() {}
  }

  assert!(
    source.reached > len / 2,
    "the parse reached {} of {len} bytes",
    source.reached
  );

  assert_eq!(
    source.hashed, source.reached,
    "a byte was read before the bytes before it"
  );
}
