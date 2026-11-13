//! The MAT reader decodes every supported layout and value shape exactly as written.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use common::{double, layouts, open, read_first, round_trip, text};
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{
  ArrayClass, ByteOrder, Cell, Char, Data, DataType, Dims, Logical, Numeric, NumericClass, Struct, Value,
};

/// A `1 x n` struct array with fields `fields`, `values` holding every element's fields in turn.
fn record(fields: &[&str], values: Vec<Value>) -> Value {
  let n = if fields.is_empty() {
    1
  } else {
    values.len() / fields.len()
  };

  Value::Struct(Struct {
    dims: Dims::row(u32::try_from(n).unwrap()),
    fields: fields.iter().map(ToString::to_string).collect(),
    values,
  })
}

#[test]
fn zero_byte_matrix_reads_as_empty_and_differs_from_a_typed_zero_by_zero_array() {
  let value = record(&["missing", "zero"], vec![Value::Empty, double([0, 0], &[])]);

  for options in layouts() {
    let read = round_trip(&value, options);
    let record = read.as_struct().unwrap();

    assert_eq!(record.get(0, "missing"), Some(&Value::Empty));

    let zero = record.get(0, "zero").unwrap().as_numeric().unwrap();
    assert_eq!(zero.dims.as_slice(), &[0, 0]);
    assert_eq!(zero.class(), NumericClass::Double);
    assert_eq!(read, value, "{options:?}");
  }
}

#[test]
fn zero_by_zero_and_one_by_zero_arrays_keep_their_dimensions() {
  let values = [
    double([0, 0], &[]),
    double([1, 0], &[]),
    Value::Char(Char {
      dims: Dims::new(&[1, 0]),
      storage: DataType::Utf8,
      units: vec![],
    }),
    Value::Cell(Cell {
      dims: Dims::new(&[0, 0]),
      items: vec![],
    }),
    Value::Struct(Struct {
      dims: Dims::new(&[1, 0]),
      fields: vec!["a".into(), "b".into()],
      values: vec![],
    }),
    Value::Struct(Struct {
      dims: Dims::new(&[1, 1]),
      fields: vec![],
      values: vec![],
    }),
  ];

  for options in layouts() {
    for value in &values {
      assert_eq!(&round_trip(value, options), value, "{options:?}");
    }
  }
}

#[test]
fn narrow_storage_converts_to_the_class_type_and_records_the_storage_type() {
  let value = Value::Numeric(Numeric {
    dims: Dims::row(3),
    storage: DataType::UInt8,
    real: Data::F64(vec![1.0, 2.0, 255.0]),
    imag: None,
  });

  let single = Value::Numeric(Numeric {
    dims: Dims::row(2),
    storage: DataType::Int16,
    real: Data::F32(vec![-300.0, 7.0]),
    imag: None,
  });

  for options in layouts() {
    let read = round_trip(&value, options);
    let numeric = read.as_numeric().unwrap();

    assert_eq!(numeric.storage, DataType::UInt8);
    assert_eq!(numeric.real.as_f64(), Some(&[1.0, 2.0, 255.0][..]));
    assert_eq!(round_trip(&single, options), single);
  }
}

#[test]
fn complex_arrays_keep_both_parts_and_their_storage_types() {
  let value = Value::Numeric(Numeric {
    dims: Dims::new(&[2, 1]),
    storage: DataType::Double,
    real: Data::F64(vec![1.5, -2.0]),
    imag: Some((DataType::Int8, Data::F64(vec![3.0, -4.0]))),
  });

  for options in layouts() {
    assert_eq!(round_trip(&value, options), value, "{options:?}");
  }
}

#[test]
fn every_numeric_class_round_trips_in_its_own_storage_type() {
  let values = [
    Data::F64(vec![f64::MIN, -0.0, f64::INFINITY]),
    Data::F32(vec![f32::MAX, 1e-40, -1.0]),
    Data::I8(vec![i8::MIN, 0, i8::MAX]),
    Data::U8(vec![0, 1, u8::MAX]),
    Data::I16(vec![i16::MIN, 0, i16::MAX]),
    Data::U16(vec![0, 1, u16::MAX]),
    Data::I32(vec![i32::MIN, 0, i32::MAX]),
    Data::U32(vec![0, 1, u32::MAX]),
    Data::I64(vec![i64::MIN, 0, i64::MAX]),
    Data::U64(vec![0, 1, u64::MAX]),
  ];

  for options in layouts() {
    for data in &values {
      let value = Value::Numeric(Numeric::new(Dims::new(&[3, 1]), data.clone()));
      assert_eq!(round_trip(&value, options), value, "{options:?}");
    }
  }
}

#[test]
fn nan_payloads_survive_bit_for_bit() {
  // MATLAB's NaN has the sign bit set; a payload-carrying NaN must not be canonicalised either.
  let bits = [0xfff8_0000_0000_0000_u64, 0x7ff8_0000_0000_0001, 0x7ff0_0000_0000_0001];

  let value = Value::Numeric(Numeric::new(
    Dims::row(3),
    Data::F64(bits.iter().map(|&b| f64::from_bits(b)).collect()),
  ));

  for options in layouts() {
    let read = round_trip(&value, options);

    let back: Vec<u64> = read
      .as_numeric()
      .unwrap()
      .real
      .as_f64()
      .unwrap()
      .iter()
      .map(|f| f.to_bits())
      .collect();

    assert_eq!(back, bits);
  }
}

#[test]
fn logical_arrays_decode_to_booleans() {
  let value = Value::Logical(Logical {
    dims: Dims::row(4),
    storage: DataType::UInt8,
    data: vec![true, false, false, true],
  });

  for options in layouts() {
    let read = round_trip(&value, options);
    assert_eq!(read, value);
    assert_eq!(read.class(), Some(ArrayClass::Numeric(NumericClass::UInt8)));
  }
}

#[test]
fn a_one_by_one_cell_holds_its_single_item() {
  let value = Value::Cell(Cell {
    dims: Dims::new(&[1, 1]),
    items: vec![text("only")],
  });

  for options in layouts() {
    let read = round_trip(&value, options);
    assert_eq!(read.as_cell().unwrap().items[0].as_char().unwrap().text(), "only");
    assert_eq!(read, value);
  }
}

#[test]
fn nested_structs_and_cells_round_trip() {
  let word = record(
    &["content", "samples"],
    vec![
      text("hello"),
      Value::Cell(Cell {
        dims: Dims::new(&[2, 1]),
        items: vec![double([1, 2], &[1.0, 2.0]), Value::Empty],
      }),
      text("world"),
      Value::Cell(Cell {
        dims: Dims::new(&[0, 0]),
        items: vec![],
      }),
    ],
  );

  let value = record(&["channel", "content"], vec![word, text("hello world")]);

  for options in layouts() {
    assert_eq!(round_trip(&value, options), value, "{options:?}");
  }
}

#[test]
fn struct_values_in_one_file_may_differ_in_field_order_and_field_set() {
  let first = record(&["a", "b"], vec![double([1, 1], &[1.0]), double([1, 1], &[2.0])]);

  let second = record(
    &["b", "c", "a"],
    vec![double([1, 1], &[20.0]), text("c"), double([1, 1], &[10.0])],
  );

  let value = Value::Cell(Cell {
    dims: Dims::row(2),
    items: vec![first, second],
  });

  for options in layouts() {
    let read = round_trip(&value, options);
    let items = &read.as_cell().unwrap().items;

    let a = |v: &Value| {
      v.as_struct()
        .unwrap()
        .get(0, "a")
        .unwrap()
        .as_numeric()
        .unwrap()
        .real
        .as_f64()
        .unwrap()[0]
    };

    assert_eq!((a(&items[0]), a(&items[1])), (1.0, 10.0));
    assert_eq!(items[1].as_struct().unwrap().fields, ["b", "c", "a"]);
    assert_eq!(items[0].as_struct().unwrap().get(0, "c"), None);
  }
}

#[test]
fn every_char_storage_type_decodes_to_the_same_utf16_code_units() {
  let s = "Paul\u{FFFD}s caf\u{e9}";
  let units: Vec<u16> = s.encode_utf16().collect();

  for storage in [DataType::Utf8, DataType::Utf16, DataType::UInt16, DataType::Utf32] {
    let value = Value::Char(Char {
      dims: Dims::row(u32::try_from(units.len()).unwrap()),
      storage,
      units: units.clone(),
    });

    for options in layouts() {
      let read = round_trip(&value, options);
      let char = read.as_char().unwrap();

      assert_eq!(char.storage, storage);
      assert_eq!(char.units, units);
      assert_eq!(char.text(), s);
      assert!(char.has_replacement());
    }
  }
}

#[test]
fn latin1_char_bytes_are_code_points() {
  let units: Vec<u16> = "caf\u{e9}".encode_utf16().collect();

  for storage in [DataType::UInt8, DataType::Int8] {
    let value = Value::Char(Char {
      dims: Dims::row(4),
      storage,
      units: units.clone(),
    });

    for options in layouts() {
      assert_eq!(round_trip(&value, options).as_char().unwrap().text(), "caf\u{e9}");
    }
  }
}

#[test]
fn a_text_stored_as_bytes_is_decoded_into_a_buffer_of_exactly_its_length() {
  // 1001 code units: a buffer grown by doubling as the text decodes would end up with room for more.
  let text: String = "caf\u{e9} ".chars().cycle().take(1001).collect();
  let units: Vec<u16> = text.encode_utf16().collect();

  for storage in [DataType::Utf8, DataType::UInt8, DataType::Int8] {
    let value = Value::Char(Char {
      dims: Dims::row(1001),
      storage,
      units: units.clone(),
    });

    for options in layouts() {
      let read = round_trip(&value, options);
      let char = read.as_char().unwrap();

      assert_eq!(char.units, units, "{storage} {options:?}");
      assert_eq!(char.units.capacity(), 1001, "{storage} {options:?}");
    }
  }
}

#[test]
fn char_matrix_rows_are_read_column_major() {
  // MATLAB ['abc'; 'def'] is stored a, d, b, e, c, f.
  let units: Vec<u16> = "adbecf".encode_utf16().collect();

  let value = Value::Char(Char {
    dims: Dims::new(&[2, 3]),
    storage: DataType::Utf16,
    units,
  });

  assert_eq!(
    round_trip(&value, WriteOptions::default()).as_char().unwrap().rows(),
    ["abc", "def"]
  );
}

#[test]
fn headers_of_both_byte_orders_are_parsed() {
  for order in [ByteOrder::Little, ByteOrder::Big] {
    let bytes = write_mat(
      &[],
      WriteOptions {
        order,
        ..WriteOptions::default()
      },
    )
    .unwrap();

    let mut file = open(bytes).unwrap();
    assert_eq!(file.header().order, order);
    assert_eq!(file.header().version, 0x0100);
    assert!(file.header().text.starts_with("MATLAB 5.0 MAT-file"));
    assert!(file.next_variable().unwrap().is_none());
  }
}

#[test]
fn a_top_level_zero_byte_matrix_is_an_empty_variable() {
  for options in layouts() {
    let bytes = write_mat(&[("ignored", &Value::Empty)], options).unwrap();
    let mut file = open(bytes.clone()).unwrap();
    let variable = file.next_variable().unwrap().unwrap();

    assert_eq!(variable.header().class, None);
    assert_eq!(variable.read().unwrap(), Value::Empty);
    assert_eq!(read_first(bytes).unwrap(), Value::Empty);
  }
}

#[test]
fn variables_are_listed_found_and_skipped_without_reading_the_others() {
  let a = double([1, 1], &[1.0]);
  let b = text("bee");
  let c = record(&["x"], vec![double([1, 1], &[3.0])]);

  for options in layouts() {
    let bytes = write_mat(&[("a", &a), ("b", &b), ("c", &c)], options).unwrap();
    let mut file = open(bytes).unwrap();
    let names: Vec<String> = file.list().unwrap().into_iter().map(|h| h.name).collect();

    assert_eq!(names, ["a", "b", "c"]);
    assert_eq!(file.find("c").unwrap().unwrap().read().unwrap(), c);
    assert_eq!(file.find("a").unwrap().unwrap().read().unwrap(), a);
    assert!(file.find("zzz").unwrap().is_none());

    // A variable dropped half-read does not disturb the next one.
    file.rewind();
    drop(file.next_variable().unwrap());

    assert_eq!(file.next_variable().unwrap().unwrap().read().unwrap(), b);
  }
}

#[test]
fn struct_array_reader_streams_the_same_elements_read_returns() {
  let fields = ["content", "rawData", "channel"];
  let mut values = Vec::new();

  for i in 0..5_u32 {
    values.push(text(&format!("trial {i}")));

    values.push(Value::Numeric(Numeric::new(
      Dims::new(&[3, i]),
      Data::F32(vec![f32::from(u16::try_from(i).unwrap()); 3 * i as usize]),
    )));

    values.push(if i % 2 == 0 {
      Value::Empty
    } else {
      record(&["w"], vec![text("w")])
    });
  }

  let value = record(&fields, values);

  for options in layouts() {
    let bytes = write_mat(&[("trials", &value)], options).unwrap();
    let mut file = open(bytes.clone()).unwrap();
    let mut reader = file.find("trials").unwrap().unwrap().into_struct_array().unwrap();

    assert_eq!(reader.len(), 5);
    assert_eq!(reader.fields(), fields);

    // A field is resolved once for the whole array; a name the array lacks has no position.
    let content = reader.field_index("content").unwrap();

    assert_eq!((content, reader.field_index("channel")), (0, Some(2)));
    assert_eq!(reader.field_index("missing"), None);

    let mut last = reader.position();
    let mut elements = Vec::new();

    while let Some(element) = reader.next_element().unwrap() {
      let position = reader.position();

      assert!(
        position.output > last.output && position.input >= last.input,
        "{options:?}"
      );

      assert!(position.input <= bytes.len() as u64);

      last = position;
      elements.push(element);
    }

    assert_eq!(elements.len(), 5);
    assert_eq!(elements[3].get("content").unwrap().as_char().unwrap().text(), "trial 3");

    let whole = value.as_struct().unwrap();

    for (element, expected) in elements.iter().zip(whole.elements()) {
      assert_eq!(element.values(), expected);
      assert_eq!(element.value(content), element.get("content"));
      assert_eq!(element.value(fields.len()), None, "past the last field");
    }
  }
}

#[test]
fn reading_a_non_struct_as_a_struct_array_is_a_typed_error() {
  let bytes = write_mat(&[("x", &double([1, 1], &[1.0]))], WriteOptions::default()).unwrap();
  let mut file = open(bytes).unwrap();

  let error = file
    .next_variable()
    .unwrap()
    .unwrap()
    .into_struct_array()
    .err()
    .unwrap();

  assert!(error.to_string().contains("not a struct"), "{error}");
}
