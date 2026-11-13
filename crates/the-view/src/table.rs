//! What every view's tables share: conversions between a table's `i64` values and the indexes and counts they
//! stand for, and a table mapped and checked once as rows of fixed width or as one run of values.

use std::path::Path;

use the_ir::IrError;
use the_store::{Npy, NpyDtype, NpyTable};

use crate::error::ViewError;

// Values of THE-IR's tables that `Recording::open` bounded; an impossible value saturates, and the slice index or
// `get` it feeds then fails rather than wrapping.
/// A table value as an index.
pub(crate) fn at(value: i64) -> usize {
  usize::try_from(value).unwrap_or(usize::MAX)
}

/// A count or index as a table value.
pub(crate) fn code(value: usize) -> i64 {
  i64::try_from(value).unwrap_or(i64::MAX)
}

// Checked once, when the table is mapped: its rows are then handed out without a `Result` and without a fallback.
/// Maps table `name` of the artifact in `dir` as rows of `W` values of `T`.
///
/// # Errors
///
/// [`ViewError::Store`] if the file does not map or its dtype is not `T`, [`ViewError::Ir`] naming `name` if its
/// shape is not `(rows, W)`.
pub(crate) fn open_rows<T: NpyDtype, const W: usize>(dir: &Path, name: &str) -> Result<NpyTable<T, W>, ViewError> {
  let table = Npy::open(dir.join(name))?;
  table.as_slice::<T>()?;

  if table.shape().len() != 2 || table.shape()[1] != W as u64 {
    return Err(ViewError::Ir(IrError::invalid(
      dir,
      format!("{name} has shape {:?}, expected width {W}", table.shape()),
    )));
  }

  Ok(table.into_table()?)
}

/// Maps the one-dimensional table `name` of the artifact in `dir`, of values of `T`; read it with [`flat`].
///
/// # Errors
///
/// [`ViewError::Store`] if the file does not map or its dtype is not `T`, [`ViewError::Ir`] naming `name` if it has
/// another rank.
pub(crate) fn open_flat<T: NpyDtype>(dir: &Path, name: &str) -> Result<NpyTable<T, 1>, ViewError> {
  let table = Npy::open(dir.join(name))?;
  table.as_slice::<T>()?;

  if table.shape().len() != 1 {
    return Err(ViewError::Ir(IrError::invalid(
      dir,
      format!("{name} has shape {:?}, expected one dimension", table.shape()),
    )));
  }

  Ok(table.into_table()?)
}

/// The values of a one-dimensional table that [`open_flat`] mapped.
pub(crate) fn flat<T: NpyDtype>(table: &NpyTable<T, 1>) -> &[T] {
  table.rows().as_flattened()
}

/// What the unit tests write tables by hand with: a view's tables without a build, sound or broken on purpose.
#[cfg(test)]
pub(crate) mod by_hand {
  use std::path::Path;

  use the_store::{Key, NpyDtype, NpyWriter, Producer, Recipe};

  use crate::error::ViewError;

  /// A key for tables written by hand, which no recipe produced; `kind` tells one such artifact from another.
  pub(crate) fn key(kind: &str) -> Key {
    Recipe::new(kind, Producer::built_in("test", "1")).key()
  }

  /// Writes `rows` into `dir` as table `name`, of shape `(rows, W)`.
  ///
  /// # Errors
  ///
  /// [`ViewError::Store`] if the file cannot be written.
  pub(crate) fn write_rows<T: NpyDtype, const W: usize>(
    dir: &Path,
    name: &str,
    rows: &[[T; W]],
  ) -> Result<(), ViewError> {
    NpyWriter::write_rows(dir, name, rows)?;

    Ok(())
  }

  /// Writes `values` into `dir` as the one-dimensional table `name`.
  ///
  /// # Errors
  ///
  /// [`ViewError::Store`] if the file cannot be written.
  pub(crate) fn write_flat<T: NpyDtype>(dir: &Path, name: &str, values: &[T]) -> Result<(), ViewError> {
    NpyWriter::write_vec(dir, name, values)?;

    Ok(())
  }
}
