//! The filter pipeline message: the filters a dataset's chunks went through when written.

use crate::hdf5::error::{Hdf5Error, Result};
use crate::hdf5::io::{Cursor, to_usize};

/// One filter of a dataset's pipeline, in the order they were applied when writing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Filter {
  /// zlib (filter 1).
  Deflate,
  /// Byte shuffle (filter 2) of elements of this many bytes.
  Shuffle(usize),
}

/// Parses a filter pipeline message (versions 1 and 2); refuses any filter but deflate and shuffle.
pub(crate) fn filters(c: &mut Cursor<'_>) -> Result<Vec<Filter>> {
  let at = c.offset();
  let version = c.u8()?;
  let count = c.u8()?;

  if version == 1 {
    c.skip(6)?;
  } else if version != 2 {
    return Err(Hdf5Error::unsupported(
      at,
      format!("filter pipeline message version {version}"),
    ));
  }

  let mut out = Vec::with_capacity(usize::from(count));

  for _ in 0..count {
    let id = c.u16()?;

    let name_len = if version == 1 || id >= 256 {
      usize::from(c.u16()?)
    } else {
      0
    };

    let _flags = c.u16()?;
    let values = usize::from(c.u16()?);

    let name_len = if version == 1 {
      name_len.div_ceil(8) * 8
    } else {
      name_len
    };

    c.skip(name_len)?;

    let first = if values > 0 { Some(c.u32()?) } else { None };
    c.skip(4 * values.saturating_sub(1))?;

    if version == 1 && values % 2 == 1 {
      c.skip(4)?;
    }

    out.push(match id {
      1 => Filter::Deflate,
      2 => Filter::Shuffle(first.map_or(1, |size| to_usize(u64::from(size)))),
      other => return Err(Hdf5Error::unsupported(at, format!("filter {other}"))),
    });
  }

  Ok(out)
}
