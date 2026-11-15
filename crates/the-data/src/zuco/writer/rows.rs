//! Tables written as NPY files: one streamed to disk as it grows, through a bounded buffer, and one written whole.

use std::path::Path;

use the_store::{FileEntry, NpyDtype, NpyWriter, StoreError};

// Tables only ever appended to go to disk as they grow, through a staging buffer of this many bytes, instead of being
// held whole until `finish` (about 41 MB for the largest ZuCo file). The NPY bytes and their hash depend only on the
// rows, in order, never on how they were split into writes.
/// Bytes of rows staged per table before they are handed to its NPY writer.
const STAGED_BYTES: usize = 64 << 10;

/// An append-only `(rows, W)` table streamed to an NPY file (`(rows,)` for `W` = 1), staged in a bounded buffer.
pub(super) struct Rows<T: NpyDtype, const W: usize> {
  /// The NPY file being written.
  writer: NpyWriter<T>,
  /// Rows not yet handed to `writer`.
  staged: Vec<[T; W]>,
  /// Rows pushed so far.
  len: usize,
}

impl<T: NpyDtype, const W: usize> Rows<T, W>
where
  [T; W]: bytemuck::Pod,
{
  /// Starts the table `relative` in `dir`, empty.
  pub(super) fn create(dir: &Path, relative: &str) -> Result<Self, StoreError> {
    let row_shape: &[u64] = if W == 1 { &[] } else { &[W as u64] };
    let capacity = (STAGED_BYTES / size_of::<[T; W]>()).max(1);

    Ok(Self {
      writer: NpyWriter::create(dir, relative, row_shape)?,
      staged: Vec::with_capacity(capacity),
      len: 0,
    })
  }

  /// Rows pushed so far.
  pub(super) fn len(&self) -> usize {
    self.len
  }

  /// Appends `row`, writing the staged rows out once the buffer is full.
  pub(super) fn push(&mut self, row: [T; W]) -> Result<(), StoreError> {
    if self.staged.len() == self.staged.capacity() {
      self.flush()?;
    }

    self.staged.push(row);
    self.len += 1;

    Ok(())
  }

  /// Hands every staged row to the NPY writer.
  fn flush(&mut self) -> Result<(), StoreError> {
    self.writer.write(bytemuck::cast_slice(&self.staged))?;
    self.staged.clear();

    Ok(())
  }

  /// Writes the remaining rows and the header; returns the file's manifest entry.
  pub(super) fn finish(mut self) -> Result<FileEntry, StoreError> {
    self.flush()?;
    self.writer.finish()
  }
}

/// Writes `rows` as an `(n, W)` NPY table at `relative` in `dir`.
pub(super) fn table<T: the_store::NpyDtype, const W: usize>(
  dir: &Path,
  relative: &str,
  rows: &[[T; W]],
) -> Result<FileEntry, StoreError>
where
  [T; W]: bytemuck::Pod,
{
  NpyWriter::<T>::write_array(
    dir,
    relative,
    &[rows.len() as u64, W as u64],
    bytemuck::cast_slice(rows),
  )
}

#[cfg(test)]
mod tests {
  use std::fs;

  use super::*;
  use crate::support::TestResult;
  use crate::zuco::layout::{NO_REF, block, node};

  #[test]
  fn a_streamed_table_is_byte_for_byte_the_array_written_whole() -> TestResult {
    let work = tempfile::tempdir()?;

    // Enough rows to fill the staging buffer several times and end on a partial one.
    let rows: Vec<[u32; node::WIDTH]> = (0..5_000_u32)
      .map(|r| [r, r ^ 0x5a5a, 7, r % 3, 0, 1, NO_REF, r])
      .collect();

    let dims: Vec<u32> = (0..70_000_u32).map(|d| d.wrapping_mul(2_654_435_761)).collect();

    let mut streamed = Rows::<u32, { node::WIDTH }>::create(work.path(), "streamed/index.npy")?;
    let mut streamed_dims = Rows::<u32, 1>::create(work.path(), "streamed/dims.npy")?;

    for &row in &rows {
      streamed.push(row)?;
    }

    for &dim in &dims {
      streamed_dims.push([dim])?;
    }

    assert_eq!((streamed.len(), streamed_dims.len()), (rows.len(), dims.len()));

    let (index, dims_entry) = (streamed.finish()?, streamed_dims.finish()?);

    let whole = table(work.path(), "whole/index.npy", &rows)?;
    let whole_dims = NpyWriter::write_array(work.path(), "whole/dims.npy", &[dims.len() as u64], &dims)?;

    for (streamed, whole) in [(&index, &whole), (&dims_entry, &whole_dims)] {
      assert_eq!(
        fs::read(work.path().join(&streamed.path))?,
        fs::read(work.path().join(&whole.path))?
      );

      assert_eq!((streamed.bytes, &streamed.blake3), (whole.bytes, &whole.blake3));
    }

    let empty = Rows::<u64, { block::WIDTH }>::create(work.path(), "streamed/blocks.npy")?.finish()?;
    let whole_empty = table::<u64, { block::WIDTH }>(work.path(), "whole/blocks.npy", &[])?;

    assert_eq!(
      fs::read(work.path().join(&empty.path))?,
      fs::read(work.path().join(&whole_empty.path))?,
      "an empty table too"
    );

    Ok(())
  }
}
