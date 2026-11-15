//! The dimensions of an array, kept inline for the ranks MATLAB writes.

use std::fmt;

// Almost every MATLAB array has two or three dimensions; keeping up to four inline spares an allocation per value.
/// The most dimensions [`Dims`] holds without a heap allocation.
const INLINE_DIMS: usize = 4;

/// The dimensions of an array, in MATLAB order (rows first).
///
/// Dereferences to `[u32]`; displays as `2x3`.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::Dims;
///
/// let dims = Dims::new(&[2, 3, 4, 5, 6]);
/// assert_eq!(dims.len(), 5);
/// assert_eq!(dims.numel(), 720);
/// assert_eq!(Dims::row(3), Dims::from([1, 3]));
/// assert_eq!(Dims::new(&[u32::MAX; 3]).checked_numel(), None);
/// ```
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Dims(DimsRepr);

/// How [`Dims`] stores its values.
// Equality and hashing are derived: `Dims::new` picks the variant from the length alone and zero-fills unused inline
// slots, so equal dimensions always have equal representations.
#[derive(Clone, PartialEq, Eq, Hash)]
enum DimsRepr {
  /// Up to [`INLINE_DIMS`] dimensions, stored in place.
  Inline {
    /// How many of `dims` are used.
    len: u8,
    /// The dimensions, zero after `len`.
    dims: [u32; INLINE_DIMS],
  },
  /// More than [`INLINE_DIMS`] dimensions.
  Heap(Box<[u32]>),
}

impl Dims {
  /// Dimensions from a slice, rows first.
  ///
  /// Up to four dimensions are stored in place, without allocating.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::mat::Dims;
  ///
  /// let dims = Dims::new(&[105, 2000]);
  ///
  /// assert_eq!(dims.as_slice(), [105, 2000]);
  /// assert_eq!((dims.numel(), dims.to_string()), (210_000, "105x2000".to_owned()));
  /// assert_eq!(Dims::row(3), Dims::new(&[1, 3]));
  /// ```
  #[must_use]
  pub fn new(dims: &[u32]) -> Self {
    if dims.len() <= INLINE_DIMS {
      let mut inline = [0; INLINE_DIMS];
      inline[..dims.len()].copy_from_slice(dims);

      #[expect(clippy::cast_possible_truncation, reason = "bounded by INLINE_DIMS above")]
      let len = dims.len() as u8;

      Self(DimsRepr::Inline { len, dims: inline })
    } else {
      Self(DimsRepr::Heap(dims.into()))
    }
  }

  /// A row vector of `n` elements: `1 x n`.
  #[must_use]
  pub fn row(n: u32) -> Self {
    Self::new(&[1, n])
  }

  /// The dimensions as a slice.
  #[must_use]
  pub fn as_slice(&self) -> &[u32] {
    match &self.0 {
      DimsRepr::Inline { len, dims } => &dims[..usize::from(*len)],
      DimsRepr::Heap(dims) => dims,
    }
  }

  /// The number of elements (the product of the dimensions; 1 for no dimensions), or `None` if it overflows `usize`.
  #[must_use]
  pub fn checked_numel(&self) -> Option<usize> {
    self
      .as_slice()
      .iter()
      .try_fold(1_usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
  }

  /// The number of elements, saturating at `usize::MAX` (the reader rejects dims whose product overflows).
  #[must_use]
  pub fn numel(&self) -> usize {
    self.checked_numel().unwrap_or(usize::MAX)
  }
}

impl std::ops::Deref for Dims {
  type Target = [u32];

  fn deref(&self) -> &[u32] {
    self.as_slice()
  }
}

impl fmt::Debug for Dims {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(self, f)
  }
}

impl fmt::Display for Dims {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for (i, d) in self.as_slice().iter().enumerate() {
      if i > 0 {
        f.write_str("x")?;
      }

      write!(f, "{d}")?;
    }

    Ok(())
  }
}

impl From<&[u32]> for Dims {
  fn from(dims: &[u32]) -> Self {
    Self::new(dims)
  }
}

impl<const N: usize> From<[u32; N]> for Dims {
  fn from(dims: [u32; N]) -> Self {
    Self::new(&dims)
  }
}
