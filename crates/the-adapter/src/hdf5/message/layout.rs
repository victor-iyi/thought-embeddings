//! The data layout message: where a dataset's raw data is stored.

use super::space::Shape;
use crate::hdf5::error::{Hdf5Error, Result};
use crate::hdf5::io::Cursor;

/// Where a dataset's raw data is stored.
///
/// # Examples
///
/// MATLAB keeps a small array in its object header and cuts a large one into deflated chunks:
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::hdf5::{Filter, Hdf5File, Layout};
/// use the_adapter::mat::{Data, Numeric, Value};
/// use the_adapter::mat73::testing::{WriteOptions, write_mat73};
///
/// let small = Value::Numeric(Numeric::new([1, 2], Data::F64(vec![1.0, 2.0])));
/// let large = Value::Numeric(Numeric::new([105, 40], Data::F64(vec![0.0; 4200])));
/// let bytes = write_mat73(&[("large", &large), ("small", &small)], WriteOptions::default())?;
///
/// let mut file = Hdf5File::open(Cursor::new(bytes))?;
/// let root = file.object(file.root())?;
/// let group = root.as_group().expect("the root is a group");
/// let small = file.child(group, "small")?.expect("the file holds it");
/// let large = file.child(group, "large")?.expect("the file holds it");
/// let (small, large) = (file.object(small)?, file.object(large)?);
/// let (small, large) = (small.as_dataset().expect("a dataset"), large.as_dataset().expect("a dataset"));
///
/// assert!(matches!(small.layout, Layout::Compact { size: 16, .. }));
/// assert!(small.filters.is_empty());
///
/// // The writer's default chunk is 16 x 52, in HDF5 order.
/// assert!(matches!(&large.layout, Layout::Chunked { chunk, element: 8, .. } if *chunk == [16, 52]));
/// assert_eq!(large.filters, [Filter::Deflate]);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Layout {
  /// In the object header itself.
  Compact {
    /// The bytes' absolute file offset (inside the header).
    at: u64,
    /// Their length.
    size: u64,
  },
  /// One run of bytes at `address` (relative), or nowhere if never written.
  Contiguous {
    /// The run's address, or `None` if it was never allocated.
    address: Option<u64>,
    /// Its size in bytes.
    size: u64,
  },
  /// Chunks indexed by a version 1 B-tree.
  Chunked {
    /// The B-tree's root node address (relative), or `None` if no chunk was written.
    btree: Option<u64>,
    /// Each chunk's shape, slowest dimension first (without the element-size entry).
    chunk: Shape,
    /// The element size the layout records, which must be the datatype's.
    element: u64,
  },
}

/// The undefined address: every byte 0xff.
pub(crate) fn defined(address: u64, offsets: u8) -> Option<u64> {
  let undefined = if offsets >= 8 {
    u64::MAX
  } else {
    (1_u64 << (8 * offsets)) - 1
  };

  (address != undefined).then_some(address)
}

/// Parses a data layout message (version 3, the one HDF5 1.8 writes by default).
pub(crate) fn layout(c: &mut Cursor<'_>, offsets: u8, lengths: u8) -> Result<Layout> {
  let at = c.offset();
  let version = c.u8()?;

  if version != 3 {
    return Err(Hdf5Error::unsupported(
      at,
      format!("data layout message version {version}"),
    ));
  }

  Ok(match c.u8()? {
    0 => {
      let size = usize::from(c.u16()?);
      let at = c.offset();
      c.skip(size)?;

      Layout::Compact { at, size: size as u64 }
    }
    1 => Layout::Contiguous {
      address: defined(c.uint(offsets)?, offsets),
      size: c.uint(lengths)?,
    },
    2 => {
      let rank = usize::from(c.u8()?);
      let btree = defined(c.uint(offsets)?, offsets);
      // The last entry is the element size, not a dimension.
      let chunk = Shape::try_from_fn(rank.saturating_sub(1), || c.u32().map(u64::from))?;
      let element = if rank > 0 { u64::from(c.u32()?) } else { 0 };

      Layout::Chunked { btree, chunk, element }
    }
    other => return Err(Hdf5Error::unsupported(at, format!("data layout class {other}"))),
  })
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn only_the_all_ones_address_is_undefined() {
    assert_eq!(defined(u64::MAX, 8), None);
    assert_eq!(defined(0xffff_ffff, 4), None);
    assert_eq!(defined(96, 8), Some(96));
  }
}
