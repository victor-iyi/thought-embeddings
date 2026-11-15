//! The dataspace message: the shape of a dataset or an attribute.

use crate::hdf5::error::{Hdf5Error, Result};
use crate::hdf5::io::Cursor;

// MATLAB writes two or three dimensions; four inline spare every object header an allocation, and HDF5's limit of 32
// still fits, on the heap.
/// The most dimensions a [`Shape`] holds without allocating.
const INLINE_RANK: usize = 4;

/// A list of dimension sizes or coordinates, slowest dimension first: up to four inline, more on the heap.
///
/// # Examples
///
/// ```
/// use the_adapter::hdf5::Shape;
///
/// let shape = Shape::from_slice(&[3, 105]);
/// assert_eq!(shape, [3, 105]);
/// assert_eq!(shape.iter().product::<u64>(), 315);
/// assert_eq!(Shape::from_slice(&[1, 2, 3, 4, 5]).len(), 5);
/// ```
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Shape(ShapeRepr);

// Invariant: a rank of at most INLINE_RANK is always inline, with zeros after it, so equal shapes compare equal.
/// How a [`Shape`] stores its dimensions.
#[derive(Clone, PartialEq, Eq, Hash)]
enum ShapeRepr {
  /// Up to [`INLINE_RANK`] dimensions.
  Inline {
    /// How many of `dims` are used.
    rank: u8,
    /// The dimensions, zero after `rank`.
    dims: [u64; INLINE_RANK],
  },
  /// More than [`INLINE_RANK`] dimensions.
  Heap(Box<[u64]>),
}

impl Shape {
  /// A shape of these dimensions.
  #[must_use]
  pub fn from_slice(dims: &[u64]) -> Self {
    if dims.len() > INLINE_RANK {
      return Self(ShapeRepr::Heap(dims.into()));
    }

    let mut inline = [0; INLINE_RANK];
    inline[..dims.len()].copy_from_slice(dims);

    #[expect(clippy::cast_possible_truncation, reason = "at most INLINE_RANK, checked above")]
    let rank = dims.len() as u8;

    Self(ShapeRepr::Inline { rank, dims: inline })
  }

  /// A shape of the `rank` values `next` yields, failing as soon as it fails.
  pub(crate) fn try_from_fn<E>(
    rank: usize,
    mut next: impl FnMut() -> std::result::Result<u64, E>,
  ) -> std::result::Result<Self, E> {
    if rank > INLINE_RANK {
      return (0..rank)
        .map(|_| next())
        .collect::<std::result::Result<Box<[u64]>, E>>()
        .map(|d| Self(ShapeRepr::Heap(d)));
    }

    let mut dims = [0; INLINE_RANK];

    for d in &mut dims[..rank] {
      *d = next()?;
    }

    #[expect(clippy::cast_possible_truncation, reason = "at most INLINE_RANK, checked above")]
    let rank = rank as u8;

    Ok(Self(ShapeRepr::Inline { rank, dims }))
  }
}

impl std::ops::Deref for Shape {
  type Target = [u64];

  fn deref(&self) -> &[u64] {
    match &self.0 {
      ShapeRepr::Inline { rank, dims } => &dims[..usize::from(*rank)],
      ShapeRepr::Heap(dims) => dims,
    }
  }
}

impl std::ops::DerefMut for Shape {
  fn deref_mut(&mut self) -> &mut [u64] {
    match &mut self.0 {
      ShapeRepr::Inline { rank, dims } => &mut dims[..usize::from(*rank)],
      ShapeRepr::Heap(dims) => dims,
    }
  }
}

impl std::fmt::Debug for Shape {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    f.debug_list().entries(self.iter()).finish()
  }
}

impl<const N: usize> PartialEq<[u64; N]> for Shape {
  fn eq(&self, other: &[u64; N]) -> bool {
    **self == other[..]
  }
}

impl PartialEq<[u64]> for Shape {
  fn eq(&self, other: &[u64]) -> bool {
    **self == *other
  }
}

/// A dataspace: its shape, slowest dimension first, or a null space with no elements.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Space {
  /// Each dimension's size; empty for a scalar.
  pub shape: Shape,
  /// Whether it is a null dataspace (no elements at all).
  pub null: bool,
}

impl Space {
  /// Elements in the space, or `None` if the product overflows.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_adapter::hdf5::{Shape, Space};
  ///
  /// let space = |shape: &[u64]| Space { shape: Shape::from_slice(shape), null: false };
  ///
  /// assert_eq!(space(&[4760, 105]).numel(), Some(499_800));
  /// assert_eq!(space(&[]).numel(), Some(1), "a scalar");
  /// assert_eq!(space(&[0, 105]).numel(), Some(0));
  /// assert_eq!(space(&[u64::MAX, 2]).numel(), None, "a forged shape");
  /// ```
  #[must_use]
  pub fn numel(&self) -> Option<u64> {
    if self.null {
      return Some(0);
    }

    self.shape.iter().try_fold(1_u64, |n, &d| n.checked_mul(d))
  }
}

/// Parses a dataspace message (versions 1 and 2) with `lengths`-byte sizes.
pub(crate) fn space(c: &mut Cursor<'_>, lengths: u8) -> Result<Space> {
  let at = c.offset();
  let version = c.u8()?;
  let ndims = c.u8()?;
  let flags = c.u8()?;

  let null = match version {
    1 => {
      c.skip(5)?;
      false
    }
    2 => c.u8()? == 2,
    other => return Err(Hdf5Error::unsupported(at, format!("dataspace message version {other}"))),
  };

  let shape = Shape::try_from_fn(usize::from(ndims), || c.uint(lengths))?;

  if flags & 1 != 0 {
    for _ in 0..ndims {
      c.uint(lengths)?;
    }
  }

  Ok(Space { shape, null })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_null_space_has_no_elements_and_a_scalar_one() {
    assert_eq!(
      Space {
        shape: Shape::from_slice(&[]),
        null: false
      }
      .numel(),
      Some(1)
    );

    assert_eq!(
      Space {
        shape: Shape::from_slice(&[3, 0]),
        null: false
      }
      .numel(),
      Some(0)
    );

    assert_eq!(
      Space {
        shape: Shape::from_slice(&[]),
        null: true
      }
      .numel(),
      Some(0)
    );

    assert_eq!(
      Space {
        shape: Shape::from_slice(&[u64::MAX, 2]),
        null: false
      }
      .numel(),
      None
    );
  }
}
