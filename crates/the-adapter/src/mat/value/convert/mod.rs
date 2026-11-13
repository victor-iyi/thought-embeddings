//! Exact conversion between numeric classes: a value converts only when every bit of it survives.

use super::numeric::{Data, each_data};
use crate::mat::types::NumericClass;

/// Builds the [`Data`] variant of `$class` by converting every element of `$v` exactly.
///
/// `None` if any value does not convert.
macro_rules! convert_into {
  ($v:expr, $class:expr) => {
    match $class {
      NumericClass::Double => convert_vec($v).map(Data::F64),
      NumericClass::Single => convert_vec($v).map(Data::F32),
      NumericClass::Int8 => convert_vec($v).map(Data::I8),
      NumericClass::UInt8 => convert_vec($v).map(Data::U8),
      NumericClass::Int16 => convert_vec($v).map(Data::I16),
      NumericClass::UInt16 => convert_vec($v).map(Data::U16),
      NumericClass::Int32 => convert_vec($v).map(Data::I32),
      NumericClass::UInt32 => convert_vec($v).map(Data::U32),
      NumericClass::Int64 => convert_vec($v).map(Data::I64),
      NumericClass::UInt64 => convert_vec($v).map(Data::U64),
    }
  };
}

/// Matches `$data` against the listed (stored type, class) pairs, each written `Stored => Target(Class)`.
///
/// `Ok` with the values widened for a listed pair, `Err` with the buffer back for any other.
macro_rules! widen_into {
  ($data:expr, $class:expr; $($from:ident => $($to:ident($name:ident)),+;)+) => {
    match ($data, $class) {
      $($((Data::$from(values), NumericClass::$name) => Ok(Data::$to(widen(&values))),)+)+
      (data, _) => Err(data),
    }
  };
}

impl Data {
  /// Converts every value to `class`, or `None` if any value is not exactly representable there.
  ///
  /// Exact means bit for bit, NaNs included: a `single` NaN widens to the `double` NaN with the same sign, quiet bit
  /// and payload, and a `double` NaN narrows only when its payload's low 29 bits are zero (else no `single` holds it).
  /// Integers never hold NaN, and have no `-0.0`.
  ///
  /// # Arguments
  ///
  /// * `class` - The class to convert to; converting to the buffer's own class returns it unchanged.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::{Data, NumericClass};
  ///
  /// assert_eq!(Data::F64(vec![3.0]).into_class(NumericClass::UInt8), Some(Data::U8(vec![3])));
  /// assert_eq!(Data::F64(vec![0.1]).into_class(NumericClass::Single), None, "0.1 has no exact single");
  /// // A NaN whose payload a single cannot carry is refused rather than silently canonicalised.
  /// let payload = Data::F64(vec![f64::from_bits(0x7ff8_0000_0000_0001)]);
  /// assert_eq!(payload.into_class(NumericClass::Single), None);
  /// ```
  #[must_use]
  pub fn into_class(self, class: NumericClass) -> Option<Self> {
    if self.class() == class {
      return Some(self);
    }

    match self.widened(class) {
      Ok(data) => Some(data),
      Err(data) => data.checked(class),
    }
  }

  // MATLAB stores a `double` whose values are small integers in the narrowest integer type that holds them, so
  // widening is the conversion real files ask for. These pairs need no check per value: the loop is a plain widening
  // the compiler can vectorise. `single` to `double` is not listed: a cast may change a NaN's payload, so NaNs go
  // through the checked path, which moves their bits by hand.
  /// The values in `class`, when every value of this buffer's type has an exact equal there.
  ///
  /// That holds for an integer type widened to a larger integer type, or to a float type that holds all of it. Any
  /// other pair gives the buffer back, untouched.
  fn widened(self, class: NumericClass) -> Result<Self, Self> {
    widen_into!(self, class;
      U8 => F64(Double), F32(Single), I16(Int16), U16(UInt16), I32(Int32), U32(UInt32), I64(Int64), U64(UInt64);
      I8 => F64(Double), F32(Single), I16(Int16), I32(Int32), I64(Int64);
      U16 => F64(Double), F32(Single), I32(Int32), U32(UInt32), I64(Int64), U64(UInt64);
      I16 => F64(Double), F32(Single), I32(Int32), I64(Int64);
      U32 => F64(Double), I64(Int64), U64(UInt64);
      I32 => F64(Double), I64(Int64);
    )
  }

  /// The values in `class`, each checked to have an exact equal there; `None` if any has none.
  fn checked(self, class: NumericClass) -> Option<Self> {
    each_data!(self, v => convert_into!(&v, class))
  }

  /// The values as booleans, or `None` if any value is neither 0 nor 1 (`-0.0` counts as 0).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::Data;
  ///
  /// assert_eq!(Data::U8(vec![1, 0, 1]).to_logical(), Some(vec![true, false, true]));
  /// assert_eq!(Data::F64(vec![-0.0, 1.0]).to_logical(), Some(vec![false, true]));
  /// assert_eq!(Data::U8(vec![2]).to_logical(), None, "2 is not a boolean");
  /// ```
  #[must_use]
  pub fn to_logical(&self) -> Option<Vec<bool>> {
    // The type MATLAB stores logicals in: two straight passes over the bytes, no check per value in the second.
    if let Self::U8(bytes) = self {
      return bytes
        .iter()
        .all(|&byte| byte <= 1)
        .then(|| bytes.iter().map(|&byte| byte == 1).collect());
    }

    self.checked_logical()
  }

  /// [`Data::to_logical`] for any type, each value compared through its exact identity.
  fn checked_logical(&self) -> Option<Vec<bool>> {
    each_data!(self, v => v.iter().map(|&x| match x.exact() {
      Exact::Int(0) | Exact::Float(0.0) | Exact::Single(0.0) => Some(false),
      Exact::Int(1) | Exact::Float(1.0) | Exact::Single(1.0) => Some(true),
      _ => None,
    }).collect())
  }
}

/// A value's exact numeric identity, used to convert between classes without silent rounding.
#[derive(Clone, Copy)]
pub(crate) enum Exact {
  /// Any integer class's value; `i128` holds all of them.
  Int(i128),
  /// A `double`.
  Float(f64),
  /// A `single`.
  Single(f32),
}

/// A numeric value type that converts exactly to and from [`Exact`].
pub(crate) trait Scalar: Copy {
  /// The value's exact identity.
  fn exact(self) -> Exact;
  /// The value of this type equal to `value`, or `None` if none is (a fraction for an integer, say).
  fn from_exact(value: Exact) -> Option<Self>;
}

/// Implements [`Scalar`] for integer types: exact from any integer in range or any integral float.
macro_rules! int_scalar {
  ($($t:ty),*) => {$(
    impl Scalar for $t {
      fn exact(self) -> Exact {
        Exact::Int(i128::from(self))
      }

      fn from_exact(value: Exact) -> Option<Self> {
        match value {
          Exact::Int(i) => Self::try_from(i).ok(),
          Exact::Float(f) => Self::try_from(float_to_int(f)?).ok(),
          Exact::Single(f) => Self::try_from(float_to_int(f64::from(f))?).ok(),
        }
      }
    }
  )*};
}

int_scalar!(i8, u8, i16, u16, i32, u32, i64, u64);

// Every integer the ten classes hold lies within +-2^64, where `f64 as i128` is exact for integral values.
/// The integer equal to `f`, or `None` if `f` is fractional, infinite or NaN.
#[expect(
  clippy::cast_possible_truncation,
  reason = "checked: the round trip below rejects any fractional or huge value"
)]
fn float_to_int(f: f64) -> Option<i128> {
  let i = f as i128;

  #[expect(clippy::cast_precision_loss, reason = "the comparison is the exactness check")]
  let back = i as f64;

  (f.is_finite() && back.to_bits() == f.to_bits()).then_some(i)
}

impl Scalar for f64 {
  fn exact(self) -> Exact {
    Exact::Float(self)
  }

  #[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "checked by the round trip"
  )]
  fn from_exact(value: Exact) -> Option<Self> {
    match value {
      Exact::Float(f) => Some(f),
      Exact::Single(f) if f.is_nan() => Some(nan_to_double(f)),
      Exact::Single(f) => Some(f64::from(f)),
      Exact::Int(i) => {
        let f = i as f64;
        (f as i128 == i).then_some(f)
      }
    }
  }
}

impl Scalar for f32 {
  fn exact(self) -> Exact {
    Exact::Single(self)
  }

  #[expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "checked by the round trip"
  )]
  fn from_exact(value: Exact) -> Option<Self> {
    match value {
      Exact::Single(f) => Some(f),
      Exact::Float(f) if f.is_nan() => nan_to_single(f),
      Exact::Float(f) => {
        let g = f as f32;
        (f64::from(g).to_bits() == f.to_bits()).then_some(g)
      }
      Exact::Int(i) => {
        let f = i as f32;
        (f as i128 == i).then_some(f)
      }
    }
  }
}

// A float cast may quiet a signalling NaN or drop payload bits (Rust leaves NaN casts' payloads unspecified), so NaN
// bits are moved by hand: a NaN converts only when every bit of it survives.
/// The bits of a `double`'s mantissa, below its exponent.
const F64_MANTISSA: u64 = (1 << 52) - 1;
/// The `double` mantissa bits a `single` has no room for (52 - 23 = 29).
const F64_ONLY_BITS: u64 = (1 << 29) - 1;

/// The `single` NaN with the sign and mantissa (quiet bit and payload) of the `double` NaN `f`.
///
/// `None` if any of the mantissa's low 29 bits, which a `single` cannot hold, is set.
fn nan_to_single(f: f64) -> Option<f32> {
  let bits = f.to_bits();
  let mantissa = bits & F64_MANTISSA;

  if mantissa & F64_ONLY_BITS != 0 {
    return None;
  }

  let sign = u32::from(bits >> 63 == 1) << 31;
  // At most 23 bits remain after the shift, so the cast keeps every one.
  let high = (mantissa >> 29) as u32;

  Some(f32::from_bits(sign | 0x7F80_0000 | high))
}

/// The `double` NaN with the sign and mantissa (quiet bit and payload) of the `single` NaN `f`, widened exactly.
fn nan_to_double(f: f32) -> f64 {
  let bits = f.to_bits();
  let sign = u64::from(bits >> 31) << 63;
  let mantissa = u64::from(bits & 0x007F_FFFF) << 29;

  f64::from_bits(sign | 0x7FF0_0000_0000_0000 | mantissa)
}

// Collecting into `Option<Vec<_>>` cannot know the length up front, so the output would grow by doubling; the length
// is known here, so the output is allocated once, at its final size.
/// Converts every value of `values` exactly to `D`, or `None` if any does not convert.
fn convert_vec<S: Scalar, D: Scalar>(values: &[S]) -> Option<Vec<D>> {
  let mut converted = Vec::with_capacity(values.len());

  for &value in values {
    converted.push(D::from_exact(value.exact())?);
  }

  Some(converted)
}

/// Converts every value of `values` to `D` with `From`, which exists only where no value can be lost.
fn widen<S: Copy, D: From<S>>(values: &[S]) -> Vec<D> {
  values.iter().map(|&value| D::from(value)).collect()
}

#[cfg(test)]
mod tests;
