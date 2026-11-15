//! Proptest strategies for MAT values, shared by the reader's property tests and those of any adapter's native parse.
//!
//! `the-data` includes this file by path, so proptest stays a dev-dependency, outside every producer's closure.

#![allow(dead_code, reason = "each test binary uses a different subset")]
#![allow(
  clippy::unwrap_used,
  reason = "test support: every length is a handful, far below u32::MAX"
)]

use proptest::prelude::*;
use proptest::sample::subsequence;
use the_adapter::mat::{Cell, Char, Data, DataType, Dims, Logical, Numeric, NumericClass, Struct, Value};

/// (class, storage) pairs where every storage value is exactly representable in the class.
const EXACT_PAIRS: &[(NumericClass, DataType)] = &[
  (NumericClass::Double, DataType::Double),
  (NumericClass::Double, DataType::Single),
  (NumericClass::Double, DataType::UInt8),
  (NumericClass::Double, DataType::Int16),
  (NumericClass::Double, DataType::UInt32),
  (NumericClass::Single, DataType::Single),
  (NumericClass::Single, DataType::Int8),
  (NumericClass::Single, DataType::UInt16),
  (NumericClass::Int8, DataType::Int8),
  (NumericClass::UInt8, DataType::UInt8),
  (NumericClass::Int16, DataType::Int16),
  (NumericClass::Int16, DataType::UInt8),
  (NumericClass::UInt16, DataType::UInt16),
  (NumericClass::Int32, DataType::Int32),
  (NumericClass::Int32, DataType::Int16),
  (NumericClass::UInt32, DataType::UInt32),
  (NumericClass::Int64, DataType::Int64),
  (NumericClass::Int64, DataType::UInt32),
  (NumericClass::UInt64, DataType::UInt64),
];

/// Any `double` but a signalling NaN.
fn floats64() -> impl Strategy<Value = f64> {
  use proptest::num::f64 as f;
  // Signalling NaNs are excluded: hardware may quiet them when widening, and MATLAB never writes them.
  f::POSITIVE | f::NEGATIVE | f::NORMAL | f::SUBNORMAL | f::ZERO | f::INFINITE | f::QUIET_NAN
}

/// Any `single` but a signalling NaN.
fn floats32() -> impl Strategy<Value = f32> {
  use proptest::num::f32 as f;
  f::POSITIVE | f::NEGATIVE | f::NORMAL | f::SUBNORMAL | f::ZERO | f::INFINITE | f::QUIET_NAN
}

/// `n` values of any kind in storage type `storage`.
fn storage_data(storage: DataType, n: usize) -> BoxedStrategy<Data> {
  use proptest::collection::vec;

  match storage {
    DataType::Double => vec(floats64(), n).prop_map(Data::F64).boxed(),
    DataType::Single => vec(floats32(), n).prop_map(Data::F32).boxed(),
    DataType::Int8 => vec(any::<i8>(), n).prop_map(Data::I8).boxed(),
    DataType::UInt8 => vec(any::<u8>(), n).prop_map(Data::U8).boxed(),
    DataType::Int16 => vec(any::<i16>(), n).prop_map(Data::I16).boxed(),
    DataType::UInt16 => vec(any::<u16>(), n).prop_map(Data::U16).boxed(),
    DataType::Int32 => vec(any::<i32>(), n).prop_map(Data::I32).boxed(),
    DataType::UInt32 => vec(any::<u32>(), n).prop_map(Data::U32).boxed(),
    DataType::Int64 => vec(any::<i64>(), n).prop_map(Data::I64).boxed(),
    DataType::UInt64 => vec(any::<u64>(), n).prop_map(Data::U64).boxed(),
    other => unreachable!("{other} is not a numeric storage type"),
  }
}

/// Two or three dimensions of 0 to 3 each, so empty arrays and ones with a third dimension both occur.
fn dims() -> impl Strategy<Value = Dims> {
  prop::collection::vec(0_u32..4, 2..=3).prop_map(|d| Dims::new(&d))
}

/// One part (real or imaginary) of `n` values of `class` stored as `storage`, an exact pair.
fn part(class: NumericClass, storage: DataType, n: usize) -> impl Strategy<Value = (DataType, Data)> {
  storage_data(storage, n).prop_map(move |data| (storage, data.into_class(class).expect("an exact pair")))
}

/// Any numeric array: real or complex, each part in a storage type that is exact for its class.
fn numeric() -> impl Strategy<Value = Value> {
  (
    dims(),
    prop::sample::select(EXACT_PAIRS),
    prop::sample::select(EXACT_PAIRS),
    any::<bool>(),
  )
    .prop_flat_map(|(dims, (class, storage), (_, imag_storage), complex)| {
      let n = dims.numel();

      // The imaginary part may use another storage type, as long as it is exact for the same class.
      let imag_storage = if EXACT_PAIRS.contains(&(class, imag_storage)) {
        imag_storage
      } else {
        storage
      };

      let imag = if complex {
        part(class, imag_storage, n).prop_map(Some).boxed()
      } else {
        Just(None).boxed()
      };

      (part(class, storage, n), imag).prop_map(move |((storage, real), imag)| {
        Value::Numeric(Numeric {
          dims: dims.clone(),
          storage,
          real,
          imag,
        })
      })
    })
}

/// A logical row of up to 5 values, stored as bytes or as doubles.
fn logical() -> impl Strategy<Value = Value> {
  (
    prop::collection::vec(any::<bool>(), 0..6),
    prop::sample::select(&[DataType::UInt8, DataType::Double][..]),
  )
    .prop_map(|(data, storage)| {
      Value::Logical(Logical {
        dims: Dims::row(u32::try_from(data.len()).unwrap()),
        storage,
        data,
      })
    })
}

/// A char row in any of the storage types text is written in.
fn char_value() -> impl Strategy<Value = Value> {
  let storages = vec![
    DataType::Utf8,
    DataType::Utf16,
    DataType::UInt16,
    DataType::Utf32,
    DataType::UInt8,
    DataType::Int8,
  ];

  (
    prop::sample::select(storages),
    prop::collection::vec(any::<char>(), 0..8),
  )
    .prop_map(|(storage, chars)| {
      let units: Vec<u16> = match storage {
        // Latin-1 holds U+0000..U+00FF; UTF-8 and UTF-32 hold whole scalar values.
        DataType::UInt8 | DataType::Int8 => chars
          .iter()
          .map(|&c| u16::from(u8::try_from(u32::from(c) % 256).unwrap()))
          .collect(),
        DataType::Utf8 | DataType::Utf32 => chars.iter().collect::<String>().encode_utf16().collect(),
        // UTF-16 storage keeps raw code units, unpaired surrogates included.
        _ => chars
          .iter()
          .map(|&c| u16::try_from(u32::from(c) & 0xFFFF).unwrap())
          .collect(),
      };

      Value::Char(Char {
        dims: Dims::row(u32::try_from(units.len()).unwrap()),
        storage,
        units,
      })
    })
}

/// Any value without children: the zero-byte `[]`, a numeric, logical or char array.
pub fn leaf() -> impl Strategy<Value = Value> {
  prop_oneof![Just(Value::Empty), numeric(), logical(), char_value()]
}

/// Any value, cells and structs nested up to four deep.
pub fn value() -> impl Strategy<Value = Value> {
  leaf().prop_recursive(4, 48, 4, |inner| {
    let names = vec!["a", "bb", "data", "label", "content", "x1"];

    prop_oneof![
      (prop::collection::vec(inner.clone(), 0..4), any::<bool>()).prop_map(|(items, column)| {
        let n = u32::try_from(items.len()).unwrap();
        let dims = if column { Dims::new(&[n, 1]) } else { Dims::row(n) };
        Value::Cell(Cell { dims, items })
      }),
      (subsequence(names, 0..4).prop_shuffle(), 0_usize..3).prop_flat_map(move |(fields, n)| {
        let fields: Vec<String> = fields.into_iter().map(String::from).collect();
        prop::collection::vec(inner.clone(), fields.len() * n).prop_map(move |values| {
          Value::Struct(Struct {
            dims: Dims::row(u32::try_from(n).unwrap()),
            fields: fields.clone(),
            values,
          })
        })
      }),
    ]
  })
}
