//! The value tree a MAT v5 array decodes into.

use super::types::{ArrayClass, DataType, Dims, NumericClass};

/// A decoded MATLAB array.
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
  /// The array's class, or `None` for [`Value::Empty`].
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

// Applies `$body` to the vector inside any variant of `Data`.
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

// Builds the `Data` variant of `$class` by converting every element of `$v` exactly.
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

  /// Number of values.
  #[must_use]
  pub fn len(&self) -> usize {
    each_data!(self, v => v.len())
  }

  /// Whether the buffer holds no values.
  #[must_use]
  pub fn is_empty(&self) -> bool {
    self.len() == 0
  }

  /// The raw bytes, in native byte order.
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
  /// A NaN converts to a NaN between `single` and `double`; integers never hold NaN.
  #[must_use]
  pub fn into_class(self, class: NumericClass) -> Option<Self> {
    if self.class() == class {
      return Some(self);
    }

    each_data!(self, v => convert_into!(v, class))
  }

  /// The values as booleans, or `None` if any value is neither 0 nor 1.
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
  /// A `1 x n` char array from text, stored as `miUTF8`.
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

  /// Each row of a 2-D char matrix as text (a `1 x n` array has one row).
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
  /// The position of a field, if the struct has it.
  #[must_use]
  pub fn field_index(&self, name: &str) -> Option<usize> {
    self.fields.iter().position(|f| f == name)
  }

  /// The field values of element `index` (column-major), in field order.
  #[must_use]
  pub fn element(&self, index: usize) -> Option<&[Value]> {
    let n = self.fields.len();
    let start = index.checked_mul(n)?;
    self.values.get(start..start.checked_add(n)?)
  }

  /// One field of one element.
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
  pub fn elements(&self) -> impl ExactSizeIterator<Item = &[Value]> + '_ {
    let n = self.fields.len();
    let count = self.values.len().checked_div(n).unwrap_or_else(|| self.len());
    (0..count).map(move |i| &self.values[i * n..(i + 1) * n])
  }
}

/// A value's exact numeric identity, used to convert between classes without silent rounding.
#[derive(Clone, Copy)]
pub(crate) enum Exact {
  Int(i128),
  Float(f64),
  Single(f32),
}

/// A numeric value type that converts exactly to and from [`Exact`].
pub(crate) trait Scalar: Copy {
  fn exact(self) -> Exact;
  fn from_exact(value: Exact) -> Option<Self>;
}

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
      Exact::Float(f) => {
        let g = f as f32;
        (f.is_nan() || f64::from(g).to_bits() == f.to_bits()).then_some(g)
      }
      Exact::Int(i) => {
        let f = i as f32;
        (f as i128 == i).then_some(f)
      }
    }
  }
}

fn convert_vec<S: Scalar, D: Scalar>(values: Vec<S>) -> Option<Vec<D>> {
  values.into_iter().map(|x| D::from_exact(x.exact())).collect()
}
