//! The element types an NPY file here may hold, and the Rust types that are their in-memory form.

use bytemuck::{Pod, Zeroable};

/// An NPY boolean: one byte, `0` or `1` (`|b1`).
///
/// A plain `bool` cannot be cast from mapped bytes (any byte but 0 and 1 would be undefined behaviour), so arrays of
/// booleans use this. Any nonzero byte reads as `true`.
///
/// # Examples
///
/// ```
/// use the_store::Bool;
///
/// assert_eq!(Bool::from(true), Bool(1));
/// assert!(bool::from(Bool(7)), "any nonzero byte is true");
/// assert!(!bool::from(Bool::default()));
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Pod, Zeroable)]
#[repr(transparent)]
pub struct Bool(
  /// The stored byte: `0` for false, `1` (or any nonzero value read from elsewhere) for true.
  pub u8,
);

impl From<bool> for Bool {
  fn from(flag: bool) -> Self {
    Self(u8::from(flag))
  }
}

impl From<Bool> for bool {
  fn from(flag: Bool) -> Self {
    flag.0 != 0
  }
}

/// The element types an NPY file here may hold: little-endian numbers and one-byte booleans.
///
/// Each variant's documentation is the numpy type string it is written as; its [`name`](Self::name) is the
/// variant in lowercase (`f32`, `bool`).
///
/// # Examples
///
/// ```
/// use the_store::{Dtype, NpyDtype};
///
/// assert_eq!(<f32 as NpyDtype>::DTYPE, Dtype::F32);
/// assert_eq!((Dtype::F32.descr(), Dtype::F32.size()), ("<f4", 4));
/// assert_eq!(Dtype::from_descr("<f4"), Some(Dtype::F32));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, crate::Closed)]
#[closed(rename_all = "lowercase")]
pub enum Dtype {
  /// `<f4`.
  F32,
  /// `<f8`.
  F64,
  /// `|u1`.
  U8,
  /// `<u2`.
  U16,
  /// `<u4`.
  U32,
  /// `<u8`.
  U64,
  /// `|i1`.
  I8,
  /// `<i2`.
  I16,
  /// `<i4`.
  I32,
  /// `<i8`.
  I64,
  /// `|b1`.
  Bool,
}

impl Dtype {
  /// The numpy type string this crate writes, for example `<f4`.
  ///
  /// # Examples
  ///
  /// ```
  /// assert_eq!(the_store::Dtype::F32.descr(), "<f4");
  /// assert_eq!(the_store::Dtype::Bool.descr(), "|b1");
  /// ```
  #[must_use]
  pub const fn descr(self) -> &'static str {
    match self {
      Self::F32 => "<f4",
      Self::F64 => "<f8",
      Self::U8 => "|u1",
      Self::U16 => "<u2",
      Self::U32 => "<u4",
      Self::U64 => "<u8",
      Self::I8 => "|i1",
      Self::I16 => "<i2",
      Self::I32 => "<i4",
      Self::I64 => "<i8",
      Self::Bool => "|b1",
    }
  }

  /// Bytes per element.
  ///
  /// # Examples
  ///
  /// ```
  /// assert_eq!(the_store::Dtype::I64.size(), 8);
  /// ```
  #[must_use]
  pub const fn size(self) -> usize {
    match self {
      Self::U8 | Self::I8 | Self::Bool => 1,
      Self::U16 | Self::I16 => 2,
      Self::F32 | Self::U32 | Self::I32 => 4,
      Self::F64 | Self::U64 | Self::I64 => 8,
    }
  }

  /// The dtype a numpy type string names, accepting the native-order spellings numpy also writes (`<u1`, `=f4`).
  ///
  /// `descr` is the `descr` value of an NPY header. `None` for big-endian (`>`) strings and for types this crate
  /// does not support (complex, strings, objects).
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::Dtype;
  ///
  /// assert_eq!(Dtype::from_descr("<u1"), Some(Dtype::U8));
  /// assert_eq!(Dtype::from_descr("=f8"), Some(Dtype::F64));
  /// assert_eq!(Dtype::from_descr(">f8"), None);
  /// ```
  #[must_use]
  pub fn from_descr(descr: &str) -> Option<Self> {
    let mut chars = descr.chars();
    let order = chars.next()?;
    let code = chars.as_str();

    if !matches!(order, '<' | '|' | '=') {
      return None;
    }

    Self::ALL.into_iter().find(|dtype| &dtype.descr()[1..] == code)
  }
}

// Sealed: a foreign implementation could pair a type with the wrong dtype and read garbage through `as_slice`.
/// Keeps [`NpyDtype`] implemented only here.
mod sealed {
  /// Implemented exactly for the types [`super::NpyDtype`] is.
  pub trait Sealed {}
}

/// A Rust type that is the in-memory form of one [`Dtype`].
///
/// These are `f32`, `f64`, the eight fixed-width integers and [`Bool`]. The trait is sealed: no other type can
/// implement it, so a type can never be paired with the wrong dtype.
///
/// # Examples
///
/// ```
/// use the_store::{Dtype, NpyDtype};
///
/// fn dtype_of<T: NpyDtype>() -> Dtype {
///   T::DTYPE
/// }
/// assert_eq!(dtype_of::<u16>(), Dtype::U16);
/// ```
pub trait NpyDtype: Pod + sealed::Sealed {
  /// The matching dtype.
  const DTYPE: Dtype;
}

/// Implements [`NpyDtype`] (and the seal) for each `type => Dtype variant` pair.
macro_rules! npy_dtype {
  ($($ty:ty => $dtype:ident),* $(,)?) => {$(
    impl sealed::Sealed for $ty {}
    impl NpyDtype for $ty {
      const DTYPE: Dtype = Dtype::$dtype;
    }
  )*};
}

npy_dtype!(
  f32 => F32, f64 => F64, u8 => U8, u16 => U16, u32 => U32, u64 => U64,
  i8 => I8, i16 => I16, i32 => I32, i64 => I64, Bool => Bool,
);

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn descr_spellings_map_to_one_dtype() {
    assert_eq!(Dtype::from_descr("<u1"), Some(Dtype::U8));
    assert_eq!(Dtype::from_descr("|u1"), Some(Dtype::U8));
    assert_eq!(Dtype::from_descr("=f4"), Some(Dtype::F32));
    assert_eq!(Dtype::from_descr(">f4"), None);
    assert_eq!(Dtype::from_descr("<c8"), None);
    assert_eq!(Dtype::from_descr(""), None);

    for dtype in Dtype::ALL {
      assert_eq!(Dtype::from_descr(dtype.descr()), Some(dtype), "{dtype:?}");

      let code: usize = dtype.descr()[2..].parse().unwrap_or_default();
      assert_eq!(dtype.size(), code, "{dtype:?}: size matches the type string");
    }
  }

  #[test]
  fn names_are_the_lowercase_variants() {
    assert_eq!(
      Dtype::NAMES,
      [
        "f32", "f64", "u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "bool"
      ]
    );
    assert_eq!(Dtype::from_name("u16"), Some(Dtype::U16));
  }

  #[test]
  fn bool_converts_both_ways_and_any_nonzero_byte_is_true() {
    assert_eq!(Bool::from(false), Bool(0));
    assert_eq!(Bool::from(true), Bool(1));
    assert!(bool::from(Bool(255)));
    assert!(!bool::from(Bool(0)));
  }
}
