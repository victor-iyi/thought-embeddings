//! The value tree a MAT v5 array decodes into.
//!
//! A [`Value`] is one array: numeric, logical, char, cell or struct, or the class-less zero-byte `[]`. Values hold
//! their data column-major, as MATLAB stores it, and keep the storage type they were read from, so a value read and
//! written again is the same bytes.
//!
//! # Examples
//!
//! ```
//! use the_adapter::mat::{Data, Numeric, Struct, Value};
//!
//! let samples = Value::Numeric(Numeric::new([1, 3], Data::F64(vec![0.5, 1.5, 2.5])));
//! let record = Struct { dims: [1, 1].into(), fields: vec!["samples".into()], values: vec![samples] };
//!
//! let values = record.get(0, "samples").and_then(Value::as_numeric).and_then(|n| n.real.as_f64());
//! assert_eq!(values, Some(&[0.5, 1.5, 2.5][..]));
//! ```

use super::types::{ArrayClass, DataType, Dims, NumericClass};

/// A decoded MATLAB array.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::{ArrayClass, Char, Value};
///
/// let text = Value::Char(Char::from_text("abc"));
/// assert_eq!(text.class(), Some(ArrayClass::Char));
/// assert_eq!(text.numel(), 3);
/// assert!(text.as_numeric().is_none());
///
/// assert_eq!(Value::Empty.class(), None);
/// assert_eq!(Value::Empty.numel(), 0);
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum Value {
  /// A zero-byte `miMATRIX` element: MATLAB's `[]` with no class, distinct from a typed `0x0` array.
  #[default]
  Empty,
  /// A numeric array (real or complex).
  Numeric(Numeric),
  /// A `logical` array.
  Logical(Logical),
  /// A `char` array.
  Char(Char),
  /// A `cell` array.
  Cell(Cell),
  /// A `struct` array.
  Struct(Struct),
}

impl Value {
  /// The array's class, or `None` for [`Value::Empty`]; a logical array reports `uint8`, its class in the file.
  #[must_use]
  pub fn class(&self) -> Option<ArrayClass> {
    Some(match self {
      Self::Empty => return None,
      Self::Numeric(n) => ArrayClass::Numeric(n.class()),
      Self::Logical(_) => ArrayClass::Numeric(NumericClass::UInt8),
      Self::Char(_) => ArrayClass::Char,
      Self::Cell(_) => ArrayClass::Cell,
      Self::Struct(_) => ArrayClass::Struct,
    })
  }

  /// The array's dimensions, or `None` for [`Value::Empty`].
  #[must_use]
  pub fn dims(&self) -> Option<&Dims> {
    Some(match self {
      Self::Empty => return None,
      Self::Numeric(n) => &n.dims,
      Self::Logical(l) => &l.dims,
      Self::Char(c) => &c.dims,
      Self::Cell(c) => &c.dims,
      Self::Struct(s) => &s.dims,
    })
  }

  /// The number of elements (`0` for [`Value::Empty`]).
  #[must_use]
  pub fn numel(&self) -> usize {
    self.dims().map_or(0, Dims::numel)
  }

  /// The numeric array, if this is one.
  #[must_use]
  pub fn as_numeric(&self) -> Option<&Numeric> {
    if let Self::Numeric(n) = self { Some(n) } else { None }
  }

  /// The char array, if this is one.
  #[must_use]
  pub fn as_char(&self) -> Option<&Char> {
    if let Self::Char(c) = self { Some(c) } else { None }
  }

  /// The cell array, if this is one.
  #[must_use]
  pub fn as_cell(&self) -> Option<&Cell> {
    if let Self::Cell(c) = self { Some(c) } else { None }
  }

  /// The struct array, if this is one.
  #[must_use]
  pub fn as_struct(&self) -> Option<&Struct> {
    if let Self::Struct(s) = self { Some(s) } else { None }
  }
}

/// A numeric array in its MATLAB class, with the on-disk storage type it was read from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Numeric {
  /// Dimensions.
  pub dims: Dims,
  /// The storage type of the real part (may be narrower than the class, e.g. `miUINT8` for a `double`).
  pub storage: DataType,
  /// Real part, column-major, in the class's value type.
  pub real: Data,
  /// Imaginary part and its storage type, for complex arrays.
  pub imag: Option<(DataType, Data)>,
}

impl Numeric {
  /// The array's class (the value type of its data).
  #[must_use]
  pub fn class(&self) -> NumericClass {
    self.real.class()
  }

  /// A real array stored in its own class's type.
  ///
  /// # Arguments
  ///
  /// * `dims` - The dimensions; their product should equal `real.len()` (not checked here; the writer and the reader
  ///   check it).
  /// * `real` - The values, column-major; their variant is the array's class.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::{Data, DataType, Numeric, NumericClass};
  ///
  /// let numeric = Numeric::new([2, 1], Data::I16(vec![-1, 1]));
  /// assert_eq!((numeric.class(), numeric.storage), (NumericClass::Int16, DataType::Int16));
  /// assert!(numeric.imag.is_none());
  /// ```
  #[must_use]
  pub fn new(dims: impl Into<Dims>, real: Data) -> Self {
    let storage = real.class().data_type();

    Self {
      dims: dims.into(),
      storage,
      real,
      imag: None,
    }
  }
}

/// A typed, column-major buffer: one variant per numeric class.
///
/// Equality is bit for bit: two `double` buffers holding the same NaN are equal, and `0.0` differs from `-0.0`.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::{Data, NumericClass};
///
/// let narrow = Data::U8(vec![0, 1, 255]);
/// assert_eq!(narrow.clone().into_class(NumericClass::Double), Some(Data::F64(vec![0.0, 1.0, 255.0])));
/// assert_eq!(narrow.clone().into_class(NumericClass::Int8), None, "255 does not fit int8");
/// assert_eq!(Data::F64(vec![f64::NAN]), Data::F64(vec![f64::NAN]));
/// assert_eq!(narrow.to_logical(), None, "255 is not a boolean");
/// ```
#[derive(Debug, Clone)]
pub enum Data {
  /// `double`.
  F64(Vec<f64>),
  /// `single`.
  F32(Vec<f32>),
  /// `int8`.
  I8(Vec<i8>),
  /// `uint8`.
  U8(Vec<u8>),
  /// `int16`.
  I16(Vec<i16>),
  /// `uint16`.
  U16(Vec<u16>),
  /// `int32`.
  I32(Vec<i32>),
  /// `uint32`.
  U32(Vec<u32>),
  /// `int64`.
  I64(Vec<i64>),
  /// `uint64`.
  U64(Vec<u64>),
}

/// Applies `$body` to the vector `$v` inside any variant of [`Data`].
macro_rules! each_data {
  ($data:expr, $v:ident => $body:expr) => {
    match $data {
      Data::F64($v) => $body,
      Data::F32($v) => $body,
      Data::I8($v) => $body,
      Data::U8($v) => $body,
      Data::I16($v) => $body,
      Data::U16($v) => $body,
      Data::I32($v) => $body,
      Data::U32($v) => $body,
      Data::I64($v) => $body,
      Data::U64($v) => $body,
    }
  };
}

/// Builds the [`Data`] variant of `$class` by converting every element of `$v` exactly; `None` if any value does not
/// convert.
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

impl Data {
  /// The class whose value type this buffer holds.
  #[must_use]
  pub fn class(&self) -> NumericClass {
    match self {
      Self::F64(_) => NumericClass::Double,
      Self::F32(_) => NumericClass::Single,
      Self::I8(_) => NumericClass::Int8,
      Self::U8(_) => NumericClass::UInt8,
      Self::I16(_) => NumericClass::Int16,
      Self::U16(_) => NumericClass::UInt16,
      Self::I32(_) => NumericClass::Int32,
      Self::U32(_) => NumericClass::UInt32,
      Self::I64(_) => NumericClass::Int64,
      Self::U64(_) => NumericClass::UInt64,
    }
  }

  /// The number of values.
  #[must_use]
  pub fn len(&self) -> usize {
    each_data!(self, v => v.len())
  }

  /// Whether the buffer holds no values.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// The values' bytes, in native byte order.
  #[must_use]
  pub fn as_bytes(&self) -> &[u8] {
    each_data!(self, v => bytemuck::cast_slice(v))
  }

  /// The `double` values, if this is a `double` buffer.
  #[must_use]
  pub fn as_f64(&self) -> Option<&[f64]> {
    if let Self::F64(v) = self { Some(v) } else { None }
  }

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

    each_data!(self, v => convert_into!(v, class))
  }

  /// The values as booleans, or `None` if any value is neither 0 nor 1 (`-0.0` counts as 0).
  #[must_use]
  pub fn to_logical(&self) -> Option<Vec<bool>> {
    each_data!(self, v => v.iter().map(|&x| match x.exact() {
      Exact::Int(0) | Exact::Float(0.0) | Exact::Single(0.0) => Some(false),
      Exact::Int(1) | Exact::Float(1.0) | Exact::Single(1.0) => Some(true),
      _ => None,
    }).collect())
  }
}

// Floating buffers compare bit for bit, so a value read twice is equal to itself even when it holds NaNs, and
// "lossless" means the same bytes, not merely `==`.
impl PartialEq for Data {
  fn eq(&self, other: &Self) -> bool {
    self.class() == other.class() && self.as_bytes() == other.as_bytes()
  }
}

impl Eq for Data {}

/// A `logical` array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Logical {
  /// Dimensions.
  pub dims: Dims,
  /// The storage type the values were read from (normally `miUINT8`).
  pub storage: DataType,
  /// Values, column-major.
  pub data: Vec<bool>,
}

/// A `char` array: MATLAB's UTF-16 code units, kept as read, plus the storage type they came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Char {
  /// Dimensions.
  pub dims: Dims,
  /// The storage type: `miUTF8`, `miUTF16`, `miUINT16`, `miUTF32`, or `miINT8`/`miUINT8` (Latin-1).
  pub storage: DataType,
  /// UTF-16 code units, column-major.
  pub units: Vec<u16>,
}

impl Char {
  /// A `1 x n` char array from text, stored as `miUTF8`; `n` counts UTF-16 code units, so `"\u{1F600}"` is
  /// `1 x 2`.
  ///
  /// # Arguments
  ///
  /// * `text` - The characters, encoded to UTF-16 code units (a length past `u32::MAX` units saturates the dims).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::Char;
  ///
  /// let char = Char::from_text("caf\u{e9}");
  /// assert_eq!(char.dims.as_slice(), &[1, 4]);
  /// assert_eq!(char.text(), "caf\u{e9}");
  /// assert_eq!(Char::from_text("\u{1F600}").dims.as_slice(), &[1, 2]);
  /// ```
  #[must_use]
  pub fn from_text(text: &str) -> Self {
    let units: Vec<u16> = text.encode_utf16().collect();
    let n = u32::try_from(units.len()).unwrap_or(u32::MAX);

    Self {
      dims: Dims::row(n),
      storage: DataType::Utf8,
      units,
    }
  }

  /// The code units decoded as text in storage (column-major) order; unpaired surrogates become U+FFFD.
  #[must_use]
  pub fn text(&self) -> String {
    String::from_utf16_lossy(&self.units)
  }

  /// Each row of a 2-D char matrix as text (a `1 x n` array has one row; a `0 x n` array none).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::{Char, DataType, Dims};
  ///
  /// // MATLAB's ['ab'; 'cd'] is stored column-major: a, c, b, d.
  /// let matrix = Char { dims: Dims::new(&[2, 2]), storage: DataType::Utf16, units: "acbd".encode_utf16().collect() };
  /// assert_eq!(matrix.rows(), ["ab", "cd"]);
  /// ```
  #[must_use]
  pub fn rows(&self) -> Vec<String> {
    let rows = self.dims.first().map_or(0, |&r| r as usize);

    if rows == 0 {
      return Vec::new();
    }

    let columns = self.units.len() / rows;

    (0..rows)
      .map(|r| {
        let row: Vec<u16> = (0..columns).map(|c| self.units[c * rows + r]).collect();
        String::from_utf16_lossy(&row)
      })
      .collect()
  }

  /// Whether any code unit is U+FFFD, the replacement character.
  #[must_use]
  pub fn has_replacement(&self) -> bool {
    self.units.contains(&0xFFFD)
  }
}

/// A `cell` array.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cell {
  /// Dimensions.
  pub dims: Dims,
  /// Elements, column-major.
  pub items: Vec<Value>,
}

/// A `struct` array with its own field names, in file order.
///
/// Two struct values in one file may hold different fields, or the same fields in a different order. Look fields up
/// by name, never by position across values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Struct {
  /// Dimensions.
  pub dims: Dims,
  /// Field names, in file order.
  pub fields: Vec<String>,
  /// Values, element-major and field-minor: element `i`, field `f` is at `i * fields.len() + f`.
  pub values: Vec<Value>,
}

impl Struct {
  /// The position of the field named `name` in [`Struct::fields`], if the struct has it.
  ///
  /// # Arguments
  ///
  /// * `name` - The field's exact name.
  #[must_use]
  pub fn field_index(&self, name: &str) -> Option<usize> {
    self.fields.iter().position(|f| f == name)
  }

  /// The field values of element `index` (a linear, column-major index from 0), in field order; `None` past the
  /// end.
  ///
  /// # Arguments
  ///
  /// * `index` - The element's linear (column-major) index, from 0.
  #[must_use]
  pub fn element(&self, index: usize) -> Option<&[Value]> {
    let n = self.fields.len();
    let start = index.checked_mul(n)?;

    self.values.get(start..start.checked_add(n)?)
  }

  /// The value of field `field` of element `index`, if both exist.
  ///
  /// # Arguments
  ///
  /// * `index` - The element's linear (column-major) index, from 0.
  /// * `field` - The field's exact name.
  #[must_use]
  pub fn get(&self, index: usize, field: &str) -> Option<&Value> {
    self.element(index)?.get(self.field_index(field)?)
  }

  /// The number of elements.
  #[must_use]
  pub fn len(&self) -> usize {
    self.dims.numel()
  }

  /// Whether the array has no elements.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// Every element's field values, in element order.
  ///
  /// A struct with no fields still yields one (empty) slice per element.
  pub fn elements(&self) -> impl ExactSizeIterator<Item = &[Value]> + '_ {
    let n = self.fields.len();
    let count = self.values.len().checked_div(n).unwrap_or_else(|| self.len());

    (0..count).map(move |i| &self.values[i * n..(i + 1) * n])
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

/// The `single` NaN with the sign and mantissa (quiet bit and payload) of the `double` NaN `f`; `None` if any of the
/// mantissa's low 29 bits, which a `single` cannot hold, is set.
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

/// Converts every value of `values` exactly to `D`, or `None` if any does not convert.
fn convert_vec<S: Scalar, D: Scalar>(values: Vec<S>) -> Option<Vec<D>> {
  values.into_iter().map(|x| D::from_exact(x.exact())).collect()
}
