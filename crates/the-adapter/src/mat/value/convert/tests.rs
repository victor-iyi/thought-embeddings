//! The widening shortcuts give, bit for bit, what the conversion that checks every value gives.

#![expect(
  clippy::cast_possible_truncation,
  clippy::cast_possible_wrap,
  reason = "test data: raw bits are cut down to each type on purpose"
)]

use proptest::prelude::*;

use super::*;

/// Every numeric class.
const CLASSES: [NumericClass; 10] = [
  NumericClass::Double,
  NumericClass::Single,
  NumericClass::Int8,
  NumericClass::UInt8,
  NumericClass::Int16,
  NumericClass::UInt16,
  NumericClass::Int32,
  NumericClass::UInt32,
  NumericClass::Int64,
  NumericClass::UInt64,
];

/// A buffer of `class` made from the raw bits `raw`.
///
/// Floats take them as their bit pattern (so NaNs of every payload, infinities and subnormals occur), integers their
/// low bits.
fn data_of(class: NumericClass, raw: &[u64]) -> Data {
  match class {
    NumericClass::Double => Data::F64(raw.iter().map(|&bits| f64::from_bits(bits)).collect()),
    NumericClass::Single => Data::F32(raw.iter().map(|&bits| f32::from_bits(bits as u32)).collect()),
    NumericClass::Int8 => Data::I8(raw.iter().map(|&bits| bits as i8).collect()),
    NumericClass::UInt8 => Data::U8(raw.iter().map(|&bits| bits as u8).collect()),
    NumericClass::Int16 => Data::I16(raw.iter().map(|&bits| bits as i16).collect()),
    NumericClass::UInt16 => Data::U16(raw.iter().map(|&bits| bits as u16).collect()),
    NumericClass::Int32 => Data::I32(raw.iter().map(|&bits| bits as i32).collect()),
    NumericClass::UInt32 => Data::U32(raw.iter().map(|&bits| bits as u32).collect()),
    NumericClass::Int64 => Data::I64(raw.iter().map(|&bits| bits as i64).collect()),
    NumericClass::UInt64 => Data::U64(raw.to_vec()),
  }
}

/// A buffer of `class` holding the small whole numbers `small`, which every class holds exactly.
fn small_data_of(class: NumericClass, small: &[u8]) -> Data {
  let values = Data::U8(small.to_vec());

  if class == NumericClass::UInt8 {
    return values;
  }

  values.checked(class).expect("every class holds 0..=127")
}

/// The capacity of the buffer inside `data`.
fn capacity(data: &Data) -> usize {
  each_data!(data, v => v.capacity())
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

  #[test]
  fn a_conversion_gives_what_checking_every_value_gives(
    raw in prop::collection::vec(any::<u64>(), 0..48),
    small in prop::collection::vec(0_u8..=127, 0..48),
  ) {
    for from in CLASSES {
      for class in CLASSES {
        // Wide values, which mostly do not convert, and small ones, which always do.
        for data in [data_of(from, &raw), small_data_of(from, &small)] {
          let expected = if from == class { Some(data.clone()) } else { data.clone().checked(class) };

          prop_assert_eq!(data.into_class(class), expected, "{} to {}", from, class);
        }
      }
    }
  }

  #[test]
  fn the_logical_shortcut_for_bytes_gives_what_checking_every_value_gives(
    bytes in prop::collection::vec(prop_oneof![0_u8..=1, any::<u8>()], 0..48),
    bits in prop::collection::vec(0_u8..=1, 0..48),
  ) {
    for data in [Data::U8(bytes), Data::U8(bits)] {
      prop_assert_eq!(data.to_logical(), data.checked_logical());
    }
  }
}

#[test]
fn every_widening_pair_is_one_the_checked_conversion_never_refuses() {
  // The extreme values of each type: if these convert under the per-value check, every value between them does.
  let extremes = [
    Data::U8(vec![u8::MIN, u8::MAX]),
    Data::I8(vec![i8::MIN, i8::MAX]),
    Data::U16(vec![u16::MIN, u16::MAX]),
    Data::I16(vec![i16::MIN, i16::MAX]),
    Data::U32(vec![u32::MIN, u32::MAX]),
    Data::I32(vec![i32::MIN, i32::MAX]),
    Data::U64(vec![u64::MIN, u64::MAX]),
    Data::I64(vec![i64::MIN, i64::MAX]),
  ];

  let mut pairs = 0;

  for data in extremes {
    for class in CLASSES {
      if let Ok(widened) = data.clone().widened(class) {
        pairs += 1;

        assert_eq!(
          Some(widened),
          data.clone().checked(class),
          "{} to {class}",
          data.class()
        );
      }
    }
  }

  // The table of `Data::widened`: 8 + 5 + 6 + 4 + 3 + 2 pairs.
  assert_eq!(pairs, 28);
}

#[test]
fn a_converted_buffer_is_allocated_once_at_its_final_size() {
  // 1001 values: a buffer grown by doubling would end up with room for more than it holds.
  let narrow = Data::U8(vec![1; 1001]);

  for class in [NumericClass::Double, NumericClass::Int8, NumericClass::UInt16] {
    let converted = narrow.clone().into_class(class).expect("ones fit every class");

    assert_eq!(capacity(&converted), 1001, "{class}");
  }

  let doubles = Data::F64(vec![2.0; 1001]);
  let narrowed = doubles.into_class(NumericClass::UInt8).expect("twos fit uint8");

  assert_eq!(capacity(&narrowed), 1001);
}
