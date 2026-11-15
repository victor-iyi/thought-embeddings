//! Numeric and logical arrays, and the typed buffers that hold numeric values.

use crate::mat::types::{DataType, Dims, NumericClass};

/// A numeric array in its MATLAB class, with the on-disk storage type it was read from.
///
/// # Examples
///
/// MATLAB stores a `double` whose values are small whole numbers in a narrower type. The reader converts the values
/// back to the class and keeps the storage type beside them:
///
/// ```
/// use the_adapter::mat::{Data, DataType, Dims, Numeric, NumericClass};
///
/// // A `double` row `[1 2 3]` as a file holds it: three bytes.
/// let counts = Numeric {
///   dims: Dims::row(3),
///   storage: DataType::UInt8,
///   real: Data::F64(vec![1.0, 2.0, 3.0]),
///   imag: None,
/// };
///
/// assert_eq!(counts.class(), NumericClass::Double);
/// assert_eq!(counts.real.as_f64(), Some(&[1.0, 2.0, 3.0][..]));
/// assert_ne!(counts, Numeric::new(Dims::row(3), Data::F64(vec![1.0, 2.0, 3.0])), "the storage type differs");
/// ```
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

// The class conversions, in the file beside this one, walk the variants with the same macro.
pub(super) use each_data;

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
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::Data;
  ///
  /// let values = Data::I16(vec![1, -1]);
  /// assert_eq!(values.as_bytes().len(), 4);
  /// assert_eq!(values.as_bytes()[..2], 1_i16.to_ne_bytes());
  /// ```
  #[must_use]
  pub fn as_bytes(&self) -> &[u8] {
    each_data!(self, v => bytemuck::cast_slice(v))
  }

  /// The `double` values, if this is a `double` buffer.
  #[must_use]
  pub fn as_f64(&self) -> Option<&[f64]> {
    if let Self::F64(v) = self { Some(v) } else { None }
  }

  /// The `single` values, if this is a `single` buffer.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::Data;
  ///
  /// let samples = Data::F32(vec![0.5, 1.5]);
  /// assert_eq!(samples.as_f32(), Some(&[0.5, 1.5][..]));
  /// assert_eq!(samples.as_f64(), None, "the buffer holds singles, not doubles");
  /// ```
  #[must_use]
  pub fn as_f32(&self) -> Option<&[f32]> {
    if let Self::F32(v) = self { Some(v) } else { None }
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
///
/// # Examples
///
/// A file stores logicals as numbers that are 0 or 1; [`Data::to_logical`] is how they become booleans:
///
/// ```
/// use the_adapter::mat::{Data, DataType, Dims, Logical};
///
/// let stored = Data::U8(vec![1, 0, 1]);
/// let fixated = Logical {
///   dims: Dims::row(3),
///   storage: DataType::UInt8,
///   data: stored.to_logical().expect("only zeros and ones"),
/// };
///
/// assert_eq!(fixated.data, [true, false, true]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Logical {
  /// Dimensions.
  pub dims: Dims,
  /// The storage type the values were read from (normally `miUINT8`).
  pub storage: DataType,
  /// Values, column-major.
  pub data: Vec<bool>,
}
