//! The MAT vocabulary converts to and from its codes exactly, and values convert between classes only without loss.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

use proptest::prelude::*;
use the_adapter::mat::{
  ArrayClass, ArrayFlags, ByteOrder, Cell, Char, Data, DataType, Dims, Logical, Numeric, NumericClass, Struct, Value,
};

#[test]
fn every_data_type_code_round_trips_and_only_the_formats_codes_are_known() {
  let known: Vec<u32> = (0..=255).filter(|&code| DataType::from_code(code).is_some()).collect();
  assert_eq!(known, [1, 2, 3, 4, 5, 6, 7, 9, 12, 13, 14, 15, 16, 17, 18]);

  for code in known {
    let dtype = DataType::from_code(code).unwrap();
    assert_eq!(dtype.code(), code);
    assert!(dtype.name().starts_with("mi"));
    assert_eq!(dtype.to_string(), dtype.name());
  }

  assert_eq!(DataType::from_code(u32::MAX), None);
}

#[test]
fn a_data_types_size_is_its_value_width_and_containers_have_none() {
  for (dtype, size) in [
    (DataType::Int8, 1),
    (DataType::Utf8, 1),
    (DataType::UInt16, 2),
    (DataType::Utf16, 2),
    (DataType::Single, 4),
    (DataType::Utf32, 4),
    (DataType::Int64, 8),
    (DataType::Double, 8),
  ] {
    assert_eq!(dtype.size(), Some(size), "{dtype}");
  }

  assert_eq!(DataType::Matrix.size(), None);
  assert_eq!(DataType::Compressed.size(), None);
}

#[test]
fn only_the_ten_numeric_storage_types_map_to_a_numeric_class_and_back() {
  for class in NumericClass::ALL {
    let storage = class.data_type();
    assert_eq!(storage.numeric_class(), Some(class));
    assert_eq!(storage.size(), Some(bytes_of(class)), "{class}");
  }

  for dtype in [
    DataType::Matrix,
    DataType::Compressed,
    DataType::Utf8,
    DataType::Utf16,
    DataType::Utf32,
  ] {
    assert_eq!(dtype.numeric_class(), None, "{dtype}");
  }
}

/// Bytes per value of `class`.
fn bytes_of(class: NumericClass) -> usize {
  match class {
    NumericClass::Int8 | NumericClass::UInt8 => 1,
    NumericClass::Int16 | NumericClass::UInt16 => 2,
    NumericClass::Int32 | NumericClass::UInt32 | NumericClass::Single => 4,
    NumericClass::Int64 | NumericClass::UInt64 | NumericClass::Double => 8,
  }
}

#[test]
fn every_array_class_code_round_trips_and_unknown_codes_are_none() {
  let known: Vec<u8> = (0..=255)
    .filter(|&code| ArrayClass::from_code(code).is_some())
    .collect();

  assert_eq!(known, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]);

  for code in known {
    let class = ArrayClass::from_code(code).unwrap();
    assert_eq!(class.code(), code);
    assert_eq!(class.to_string(), class.name());
  }

  let names: Vec<&str> = (1..=5)
    .chain(16..=17)
    .map(|c| ArrayClass::from_code(c).unwrap().name())
    .collect();

  assert_eq!(
    names,
    [
      "cell",
      "struct",
      "object",
      "char",
      "sparse",
      "function_handle",
      "opaque"
    ]
  );

  assert_eq!(NumericClass::from_code(5), None);
  assert_eq!(NumericClass::from_code(16), None);
}

#[test]
fn numeric_classes_are_listed_in_class_code_order_with_matlabs_names() {
  let codes: Vec<u8> = NumericClass::ALL.iter().map(|c| c.code()).collect();
  assert_eq!(codes, (6..=15).collect::<Vec<_>>());

  let names: Vec<String> = NumericClass::ALL.iter().map(ToString::to_string).collect();

  assert_eq!(
    names,
    [
      "double", "single", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"
    ]
  );
}

#[test]
fn every_flag_byte_decodes_to_its_three_bits_and_encodes_back_without_the_others() {
  for byte in 0..=u8::MAX {
    let flags = ArrayFlags::from_byte(byte);
    assert_eq!(flags.complex, byte & 0x08 != 0);
    assert_eq!(flags.global, byte & 0x04 != 0);
    assert_eq!(flags.logical, byte & 0x02 != 0);
    assert_eq!(flags.to_byte(), byte & 0x0E);
    assert_eq!(ArrayFlags::from_byte(flags.to_byte()), flags);
  }
}

#[test]
fn byte_orders_decode_what_they_encode_and_native_matches_the_machine() {
  for order in [ByteOrder::Little, ByteOrder::Big] {
    for value in [0, 1, 0x0102_0304, u32::MAX] {
      assert_eq!(order.u32(order.u32_bytes(value)), value);
    }
  }

  assert_eq!(ByteOrder::Little.u32_bytes(0x0102_0304), [4, 3, 2, 1]);
  assert_eq!(ByteOrder::Big.u32_bytes(0x0102_0304), [1, 2, 3, 4]);
  assert_eq!(ByteOrder::Little.u16([1, 2]), 0x0201);

  let native = if 1_u16.to_ne_bytes()[0] == 1 {
    ByteOrder::Little
  } else {
    ByteOrder::Big
  };

  assert_eq!(ByteOrder::NATIVE, native);
}

#[test]
fn dims_beyond_the_inline_capacity_behave_like_short_ones() {
  for dims in [&[][..], &[3], &[2, 3], &[1, 2, 3, 4], &[1, 2, 3, 4, 5], &[2; 9]] {
    let value = Dims::new(dims);
    assert_eq!(value.as_slice(), dims);
    assert_eq!(&*value, dims, "deref gives the same slice");
    assert_eq!(value.clone(), value);
    assert_eq!(Dims::from(dims), value);

    let product: usize = dims.iter().map(|&d| d as usize).product();
    assert_eq!(value.numel(), product);

    let shown: Vec<String> = dims.iter().map(ToString::to_string).collect();
    assert_eq!(value.to_string(), shown.join("x"));
    assert_eq!(format!("{value:?}"), value.to_string());
  }

  assert_ne!(
    Dims::new(&[1, 2, 3, 4]),
    Dims::new(&[1, 2, 3, 4, 1]),
    "a trailing 1 is still a dimension"
  );

  assert_ne!(Dims::new(&[2, 0]), Dims::new(&[2]), "a zero is not padding");
}

#[test]
fn dims_whose_product_overflows_have_no_checked_count_and_a_saturated_one() {
  let huge = Dims::new(&[u32::MAX; 3]);
  assert_eq!(huge.checked_numel(), None);
  assert_eq!(huge.numel(), usize::MAX);
  assert_eq!(Dims::new(&[u32::MAX, 0, u32::MAX]).checked_numel(), Some(0));
  assert_eq!(Dims::row(7), Dims::from([1, 7]));
}

#[test]
fn integral_values_convert_between_any_classes_that_hold_them() {
  let small = Data::I16(vec![-128, 0, 127]);

  for class in [
    NumericClass::Int8,
    NumericClass::Int32,
    NumericClass::Int64,
    NumericClass::Double,
    NumericClass::Single,
  ] {
    let converted = small.clone().into_class(class).unwrap();
    assert_eq!(converted.class(), class);
    assert_eq!(converted.len(), 3);
    assert_eq!(converted.into_class(NumericClass::Int16).unwrap(), small, "{class}");
  }
}

#[test]
fn a_conversion_that_would_change_any_value_is_refused() {
  let cases = [
    (Data::I16(vec![0, 128]), NumericClass::Int8),
    (Data::I8(vec![0, -1]), NumericClass::UInt64),
    (Data::F64(vec![0.5]), NumericClass::Int32),
    (Data::F64(vec![f64::NAN]), NumericClass::Int32),
    (Data::F64(vec![f64::INFINITY]), NumericClass::Int64),
    (Data::F64(vec![1e-50]), NumericClass::Single),
    (Data::F64(vec![0.1]), NumericClass::Single),
    (Data::U64(vec![(1 << 53) + 1]), NumericClass::Double),
    (Data::I32(vec![(1 << 24) + 1]), NumericClass::Single),
    (Data::F32(vec![3e9]), NumericClass::Int32),
    // An integer has no negative zero, so the sign would be lost.
    (Data::F64(vec![-0.0]), NumericClass::Int8),
  ];

  for (data, class) in cases {
    assert_eq!(data.clone().into_class(class), None, "{data:?} -> {class}");
  }
}

#[test]
fn floats_widen_and_narrow_exactly_nans_included() {
  let narrow = Data::F32(vec![0.1, -0.0, f32::INFINITY, f32::MIN_POSITIVE]);
  let wide = narrow.clone().into_class(NumericClass::Double).unwrap();

  assert_eq!(wide.into_class(NumericClass::Single).unwrap(), narrow);

  let nan = Data::F64(vec![f64::NAN]).into_class(NumericClass::Single).unwrap();
  assert!(matches!(&nan, Data::F32(v) if v[0].is_nan()));

  assert_eq!(
    Data::U64(vec![u64::MAX]).into_class(NumericClass::UInt64).unwrap(),
    Data::U64(vec![u64::MAX])
  );
}

/// The bits of each value of a `single` buffer, or of a `double` buffer.
fn bits(data: &Data) -> Vec<u64> {
  match data {
    Data::F32(v) => v.iter().map(|f| u64::from(f.to_bits())).collect(),
    Data::F64(v) => v.iter().map(|f| f.to_bits()).collect(),
    other => panic!("not a float buffer: {other:?}"),
  }
}

#[test]
fn a_nan_converts_between_single_and_double_only_with_every_bit_kept() {
  // Sign, quiet bit and payload: MATLAB's negative quiet NaN, a positive quiet NaN, a signalling NaN with a payload
  // in the bits both widths share, and a quiet NaN whose payload uses a single's last mantissa bit.
  let singles = [0xFFC0_0000_u32, 0x7FC0_0000, 0x7F80_0001, 0x7FC0_0001];

  let doubles = [
    0xFFF8_0000_0000_0000_u64,
    0x7FF8_0000_0000_0000,
    0x7FF0_0000_2000_0000,
    0x7FF8_0000_2000_0000,
  ];

  let narrow = Data::F32(singles.iter().map(|&b| f32::from_bits(b)).collect());
  let wide = Data::F64(doubles.iter().map(|&b| f64::from_bits(b)).collect());

  let widened = narrow.clone().into_class(NumericClass::Double).unwrap();
  let narrowed = wide.into_class(NumericClass::Single).unwrap();

  assert_eq!(
    bits(&widened),
    doubles,
    "a single NaN widens to the double with the same sign and payload"
  );

  assert_eq!(
    bits(&narrowed),
    bits(&narrow),
    "and narrows back to exactly the same bits"
  );

  // A payload in a double's low 29 mantissa bits has no single to land in: refused, not canonicalised.
  for lost in [0x7FF8_0000_0000_0001_u64, 0x7FF0_0000_1000_0000, 0xFFF8_0000_0000_0100] {
    assert_eq!(
      Data::F64(vec![f64::from_bits(lost)]).into_class(NumericClass::Single),
      None,
      "{lost:#018x}"
    );
  }
}

#[test]
fn buffers_compare_bit_for_bit_not_by_float_equality() {
  assert_eq!(Data::F64(vec![f64::NAN]), Data::F64(vec![f64::NAN]));
  assert_ne!(Data::F64(vec![0.0]), Data::F64(vec![-0.0]));
  assert_ne!(Data::I32(vec![1]), Data::U32(vec![1]), "the class is part of the value");
  assert_eq!(Data::U16(vec![1, 2]).as_bytes().len(), 4);
  assert!(Data::I64(vec![]).is_empty());
  assert_eq!(Data::I64(vec![]).as_f64(), None);
}

#[test]
fn only_zeros_and_ones_of_any_class_are_booleans() {
  assert_eq!(Data::U8(vec![0, 1]).to_logical(), Some(vec![false, true]));
  assert_eq!(Data::F64(vec![1.0, -0.0]).to_logical(), Some(vec![true, false]));
  assert_eq!(Data::F32(vec![0.0, 1.0]).to_logical(), Some(vec![false, true]));
  assert_eq!(Data::I64(vec![-1]).to_logical(), None);
  assert_eq!(Data::F64(vec![0.5]).to_logical(), None);
  assert_eq!(Data::F64(vec![f64::NAN]).to_logical(), None);
  assert_eq!(Data::U16(vec![]).to_logical(), Some(vec![]));
}

#[test]
fn value_accessors_answer_only_for_their_own_kind() {
  let numeric = Value::Numeric(Numeric::new([2, 2], Data::F32(vec![1.0; 4])));

  let logical = Value::Logical(Logical {
    dims: Dims::row(1),
    storage: DataType::UInt8,
    data: vec![true],
  });

  let cell = Value::Cell(Cell {
    dims: Dims::new(&[0, 3]),
    items: vec![],
  });

  let record = Value::Struct(Struct {
    dims: Dims::row(1),
    fields: vec![],
    values: vec![],
  });

  assert_eq!(numeric.class(), Some(ArrayClass::Numeric(NumericClass::Single)));
  assert_eq!(numeric.numel(), 4);
  assert!(numeric.as_numeric().is_some() && numeric.as_char().is_none() && numeric.as_cell().is_none());
  assert_eq!(logical.class(), Some(ArrayClass::Numeric(NumericClass::UInt8)));
  assert!(logical.as_numeric().is_none(), "a logical array is not numeric");
  assert_eq!(cell.numel(), 0);
  assert_eq!(cell.dims().map(Dims::as_slice), Some(&[0, 3][..]));
  assert!(cell.as_cell().is_some() && cell.as_struct().is_none());
  assert_eq!(record.class(), Some(ArrayClass::Struct));
  assert!(record.as_struct().is_some());
  assert_eq!(Value::default(), Value::Empty);
  assert_eq!(Value::Empty.dims(), None);
}

#[test]
fn struct_lookups_are_by_name_and_bounded_by_the_elements() {
  let record = Struct {
    dims: Dims::row(2),
    fields: vec!["a".into(), "b".into()],
    values: vec![
      Value::Char(Char::from_text("a0")),
      Value::Empty,
      Value::Char(Char::from_text("a1")),
      Value::Char(Char::from_text("b1")),
    ],
  };

  assert_eq!(record.len(), 2);
  assert!(!record.is_empty());
  assert_eq!(record.field_index("b"), Some(1));
  assert_eq!(record.field_index("c"), None);

  assert_eq!(
    record.get(1, "a").and_then(Value::as_char).map(Char::text).as_deref(),
    Some("a1")
  );

  assert_eq!(record.get(0, "b"), Some(&Value::Empty));
  assert_eq!(record.get(2, "a"), None);
  assert_eq!(record.get(0, "c"), None);
  assert_eq!(record.element(1).map(<[Value]>::len), Some(2));
  assert_eq!(record.element(2), None);

  // With two fields, element 2^63 starts at offset 2^64, which wraps to 0 if unchecked.
  for index in [usize::MAX, usize::MAX / 2 + 1] {
    assert_eq!(
      record.element(index),
      None,
      "an index whose offset overflows is out of range"
    );
  }

  let elements: Vec<&[Value]> = record.elements().collect();
  assert_eq!(elements.len(), 2);
  assert_eq!(elements[1], &record.values[2..]);
}

#[test]
fn a_struct_with_no_fields_still_has_one_empty_element_per_element() {
  let record = Struct {
    dims: Dims::row(3),
    fields: vec![],
    values: vec![],
  };

  assert_eq!(record.elements().len(), 3);
  assert!(record.elements().all(<[Value]>::is_empty));
  assert_eq!(record.element(2), Some(&[][..]));

  let empty = Struct {
    dims: Dims::new(&[0, 0]),
    fields: vec!["a".into()],
    values: vec![],
  };

  assert!(empty.is_empty());
  assert_eq!(empty.elements().len(), 0);
}

#[test]
fn char_rows_are_read_column_major_and_degenerate_shapes_have_no_text() {
  let matrix = Char {
    dims: Dims::new(&[3, 2]),
    storage: DataType::Utf16,
    units: "abcdef".encode_utf16().collect(),
  };

  assert_eq!(matrix.rows(), ["ad", "be", "cf"]);
  assert_eq!(matrix.text(), "abcdef", "text is in storage order");

  let no_rows = Char {
    dims: Dims::new(&[0, 5]),
    storage: DataType::Utf8,
    units: vec![],
  };

  assert_eq!(no_rows.rows(), Vec::<String>::new());

  let empty_row = Char::from_text("");
  assert_eq!(empty_row.dims.as_slice(), &[1, 0]);
  assert_eq!(empty_row.rows(), [""]);
}

#[test]
fn an_unpaired_surrogate_reads_as_a_replacement_but_is_kept_as_written() {
  let lone = Char {
    dims: Dims::row(2),
    storage: DataType::Utf16,
    units: vec![0xD800, u16::from(b'x')],
  };

  assert_eq!(lone.text(), "\u{FFFD}x");
  assert!(!lone.has_replacement(), "the stored unit is the surrogate, not U+FFFD");
  assert_eq!(lone.units[0], 0xD800);
}

proptest! {
  #[test]
  fn any_integer_survives_a_round_trip_through_double_when_it_is_within_2_pow_53(value in -(1_i64 << 53)..=(1_i64 << 53)) {
    let wide = Data::I64(vec![value]).into_class(NumericClass::Double).unwrap();
    prop_assert_eq!(wide.into_class(NumericClass::Int64).unwrap(), Data::I64(vec![value]));
  }

  #[test]
  fn a_conversion_that_succeeds_converts_back_to_the_same_bits(bits in any::<u64>(), class_index in 0_usize..10) {
    let data = Data::F64(vec![f64::from_bits(bits)]);
    let class = NumericClass::ALL[class_index];
    if let Some(converted) = data.clone().into_class(class) {
      let back = converted.into_class(NumericClass::Double).unwrap();
      // Equality is bit for bit, so this holds for NaNs too: none loses its sign, quiet bit or payload.
      prop_assert_eq!(back, data);
    }
  }

  #[test]
  fn every_single_nan_widens_and_narrows_back_to_its_own_bits(negative in any::<bool>(), mantissa in 1_u32..(1 << 23)) {
    let nan = u32::from(negative) << 31 | 0x7F80_0000 | mantissa;
    let narrow = Data::F32(vec![f32::from_bits(nan)]);

    let wide = narrow.clone().into_class(NumericClass::Double).unwrap();

    prop_assert_eq!(bits(&wide), [u64::from(nan >> 31) << 63 | 0x7FF0_0000_0000_0000 | u64::from(mantissa) << 29]);
    prop_assert_eq!(wide.into_class(NumericClass::Single).unwrap(), narrow);
  }

  #[test]
  fn a_double_nan_narrows_exactly_when_a_single_can_hold_its_payload(
    negative in any::<bool>(),
    high in 0_u64..(1 << 23),
    low in prop_oneof![Just(0_u64), 1_u64..(1 << 29)],
  ) {
    prop_assume!(high | low != 0, "a zero mantissa is infinity, not NaN");
    let nan = u64::from(negative) << 63 | 0x7FF0_0000_0000_0000 | high << 29 | low;

    let narrowed = Data::F64(vec![f64::from_bits(nan)]).into_class(NumericClass::Single);

    if low == 0 {
      let back = narrowed.unwrap().into_class(NumericClass::Double).unwrap();
      prop_assert_eq!(bits(&back), [nan]);
    } else {
      prop_assert_eq!(narrowed, None);
    }
  }
}
