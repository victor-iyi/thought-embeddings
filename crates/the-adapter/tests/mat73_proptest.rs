//! Any value a MAT v7.3 file can hold reads back as written, in every layout, whole or streamed.
//!
//! A cut file fails with a typed error, never a panic; and a parse through a source that fingerprints what it reads
//! leaves the fingerprint nothing to read again.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

use std::io::Cursor;

use proptest::prelude::*;
use the_adapter::mat::{Char, DataType, Logical, Numeric, Struct, Value};
use the_adapter::mat73::testing::{WriteOptions, write_mat73};
use the_adapter::mat73::{Mat73Error, Mat73File};
use the_adapter::testing::strategies::value;

/// `value` as a v7.3 file holds it, or `None` if v7.3 cannot hold it.
///
/// Storage types become the class's own (a char `miUINT16`), an empty struct array loses its fields, and complex values
/// or field-less struct arrays of other than one element have no v7.3 form this reader accepts.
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

/// Any layout the writer has.
///
/// Compact, contiguous or chunked datasets (of any number of dimensions, shuffled or not, some chunks stored
/// unfiltered), B-trees of one node or of several levels, object headers in one block or continued in others.
fn layout() -> impl Strategy<Value = WriteOptions> {
  let chunks = (any::<bool>(), 1_u64..5, 1_u64..5, any::<bool>(), any::<bool>());
  let plain_every = prop_oneof![Just(None), (1_usize..4).prop_map(Some)];
  let fanout = prop_oneof![Just(None), (2_u16..5).prop_map(Some)];
  let header_block = prop_oneof![Just(None), (16_usize..200).prop_map(Some)];

  (0_usize..64, chunks, plain_every, fanout, header_block).prop_map(
    |(compact_up_to, (chunked, a, b, shuffle, chunk_any_rank), plain_every, fanout, header_block)| WriteOptions {
      compact_up_to,
      chunk: chunked.then_some([a, b]),
      shuffle,
      chunk_any_rank,
      plain_every,
      fanout,
      header_block,
    },
  )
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

    // Read in order (as for a source that fingerprints what it reads), the values are the same.
    let mut ordered = Mat73File::open_with(Cursor::new(bytes), true).unwrap();

    prop_assert_eq!(ordered.read("v").unwrap(), Some(value));
  }

  #[test]
  fn streamed_struct_elements_equal_the_whole_struct(value in value(), options in layout()) {
    let Some(Value::Struct(whole)) = as_v73(&value) else { return Ok(()) };
    let bytes = write_mat73(&[("s", &Value::Struct(whole.clone()))], options).unwrap();
    let expected: Vec<Vec<Value>> = whole.elements().map(<[Value]>::to_vec).collect();

    let mut file = Mat73File::open(Cursor::new(bytes)).unwrap();
    let mut array = file.struct_array("s").unwrap().unwrap();

    prop_assert_eq!(array.fields(), &whole.fields[..]);
    prop_assert_eq!(array.dims(), &whole.dims);
    prop_assert_eq!(array.len(), expected.len());

    let mut streamed = Vec::new();

    while let Some(element) = array.next_element().unwrap() {
      prop_assert_eq!(element.index(), streamed.len());
      streamed.push(element.into_values());
    }

    prop_assert_eq!(&streamed, &expected);

    // As an iterator from any element on, it yields the same elements; one read twice is the same twice.
    for start in 0..=expected.len() {
      array.skip_to(start);
      prop_assert_eq!(array.size_hint(), (expected.len() - start, Some(expected.len() - start)));

      let rest: Vec<Vec<Value>> = array.by_ref().map(|element| element.unwrap().into_values()).collect();

      prop_assert_eq!(&rest[..], &expected[start..]);
    }
  }

  #[test]
  fn a_cut_or_corrupted_file_is_an_error_not_a_panic(
    value in value(),
    cut in any::<prop::sample::Index>(),
    flip in any::<prop::sample::Index>(),
    options in layout(),
  ) {
    let Some(value) = as_v73(&value) else { return Ok(()) };
    let bytes = write_mat73(&[("v", &value)], options).unwrap();
    let cut_bytes = bytes[..cut.index(bytes.len())].to_vec();

    let mut flipped = bytes.clone();
    let at = 512 + flip.index(bytes.len() - 512);
    flipped[at] ^= 0x5a;

    for bytes in [cut_bytes, flipped] {
      for in_order in [false, true] {
        if let Ok(mut file) = Mat73File::open_with(Cursor::new(&bytes), in_order) {
          let _ = file.read("v");
        }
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

  // Told apart from a broken file by its kind, not by its text, and the file is still good for a whole read.
  assert!(
    matches!(&error, Mat73Error::WrongClass { name, expected: "struct", found } if name == "v" && found == "char"),
    "{error:?}"
  );

  assert_eq!(error.to_string(), "variable \"v\" is char, not a struct");
  assert!(file.read("v").unwrap().is_some());
}

#[test]
fn a_struct_array_decoded_one_element_ahead_yields_the_elements_of_the_plain_loop() {
  use the_adapter::mat::{Data, Dims};

  let samples = |seed: u32| {
    Value::Numeric(Numeric::new(
      [105, 30],
      Data::F64((0..3150).map(|v| f64::from(v + seed)).collect()),
    ))
  };

  let value = Struct {
    dims: Dims::row(12),
    fields: vec!["rawData".into(), "missing".into()],
    values: (0..12).flat_map(|i| [samples(i), Value::Empty]).collect(),
  };

  let expected: Vec<Vec<Value>> = value.elements().map(<[Value]>::to_vec).collect();
  let bytes = write_mat73(&[("sentenceData", &Value::Struct(value))], WriteOptions::default()).unwrap();

  for threads in [1, 3] {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let mut file = Mat73File::open(Cursor::new(&bytes)).unwrap();
    let array = file.struct_array("sentenceData").unwrap().unwrap();
    let mut decoded = Vec::new();

    // The array moves to the pool's other threads, one element at a time; the closure stays on this one.
    pool
      .install(|| {
        the_adapter::ahead(array, |element| {
          decoded.push(element.into_values());

          Ok::<(), Mat73Error>(())
        })
      })
      .unwrap();

    assert_eq!(decoded, expected, "{threads} threads");
  }
}

#[test]
fn a_struct_array_over_the_engines_source_can_be_handed_to_another_thread() {
  /// Compiles only for a type that may move to another thread.
  fn sendable<T: Send>() {}

  sendable::<Mat73File<&mut the_adapter::Source>>();
  sendable::<the_adapter::mat73::StructArray<'_, &mut the_adapter::Source>>();
  sendable::<the_adapter::mat73::StructArray<'_, std::fs::File>>();
}

#[test]
fn an_empty_struct_array_streams_nothing() {
  use the_adapter::mat::Dims;

  for dims in [Dims::new(&[0, 0]), Dims::row(0), Dims::new(&[3, 0, 2])] {
    let value = Value::Struct(Struct {
      dims: dims.clone(),
      fields: vec!["id".into(), "samples".into()],
      values: Vec::new(),
    });

    let bytes = write_mat73(&[("t", &value)], WriteOptions::default()).unwrap();
    let mut file = Mat73File::open(Cursor::new(bytes)).unwrap();
    let mut array = file.struct_array("t").unwrap().unwrap();

    // A v7.3 file keeps an empty array's dims and nothing else: its field names are gone.
    assert!(array.is_empty());
    assert_eq!(array.dims(), &dims);
    assert_eq!(array.fields(), [] as [String; 0]);
    assert!(array.next_element().unwrap().is_none());
  }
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
