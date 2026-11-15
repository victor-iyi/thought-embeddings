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

mod container;
mod convert;
mod numeric;
mod text;

pub use container::{Cell, Struct};
pub use numeric::{Data, Logical, Numeric};
pub use text::{Char, decode_utf16_le};

use super::types::{ArrayClass, Dims, NumericClass};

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

  /// The logical array, if this is one.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::{DataType, Dims, Logical, Value};
  ///
  /// let flags = Value::Logical(Logical { dims: Dims::row(2), storage: DataType::UInt8, data: vec![true, false] });
  /// assert_eq!(flags.as_logical().map(|logical| &logical.data[..]), Some(&[true, false][..]));
  /// assert!(flags.as_numeric().is_none(), "a logical array is not a numeric one");
  /// ```
  #[must_use]
  pub fn as_logical(&self) -> Option<&Logical> {
    if let Self::Logical(l) = self { Some(l) } else { None }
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
