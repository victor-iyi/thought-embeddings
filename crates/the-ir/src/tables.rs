//! Shared by the readers of mapped tables: typed row views, and a row check that uses every core on a large table.

use std::path::Path;

use rayon::prelude::*;
use the_store::Npy;

use crate::error::IrError;

// A row check compares a few integers, so a piece must hold many rows to pay for handing it to another core. A
// smaller table never leaves the calling thread.
/// Rows from which a table is checked or counted in parallel, and the smallest piece handed to one core.
pub(crate) const PARALLEL_ROWS: usize = 4096;

// A text check decodes, normalises and hashes its unit, far more work than a row check, so a shorter piece already
// pays for the hand-off and a table of a few thousand units uses every core.
/// Units from which a text table is checked in parallel, and the smallest piece handed to one core.
pub(crate) const PARALLEL_TEXTS: usize = 512;

/// Views a two-dimensional NPY table as rows of `W` values of `T`, without a copy.
///
/// `name` is formatted only when an error is raised, so a caller on a hot path can pass a lazy
/// [`Display`](std::fmt::Display) instead of a built `String`.
///
/// # Errors
///
/// [`IrError::Invalid`] if the table is not `(n, W)`, and [`IrError::Store`] if its dtype is not `T`.
pub(crate) fn typed<'a, T: the_store::NpyDtype, const W: usize>(
  dir: &Path,
  name: impl std::fmt::Display,
  npy: &'a Npy,
) -> Result<&'a [[T; W]], IrError> {
  // The store's row view also takes a one-dimensional array as rows of one value; an IR table is always `(n, W)`.
  if npy.shape().len() != 2 || npy.shape()[1] != W as u64 {
    return Err(IrError::invalid(
      dir,
      format!("{name} has shape {:?}, expected (n, {W})", npy.shape()),
    ));
  }

  Ok(npy.rows::<T, W>()?)
}

/// The failure of the lowest row in `0..rows` that `check` refuses, or `None` when it accepts every row.
///
/// Fewer than `piece` rows are checked on the calling thread; more are split into pieces of at least `piece` rows,
/// one per core. `check` must judge a row from the tables alone, never from what an earlier call saw: rows are checked out of order
/// on a large table. The answer is the same for any number of threads, because the lowest failing row wins.
pub(crate) fn first_failure<E: Send>(
  rows: usize,
  piece: usize,
  check: impl Fn(usize) -> Option<E> + Sync,
) -> Option<E> {
  if rows < piece {
    return (0..rows).find_map(check);
  }

  (0..rows).into_par_iter().with_min_len(piece).find_map_first(&check)
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_lowest_failing_row_is_reported_on_small_and_large_tables_for_every_piece_length() {
    for piece in [PARALLEL_ROWS, PARALLEL_TEXTS] {
      for rows in [0, 1, piece - 1, piece, 8 * piece + 3] {
        assert_eq!(
          first_failure(rows, piece, |_| None::<usize>),
          None,
          "{rows} rows in pieces of {piece}, none refused"
        );

        // Every third row fails; the lowest one must be the answer however the rows are split between threads.
        let failing = |row: usize| (row % 3 == 2).then_some(row);
        assert_eq!(
          first_failure(rows, piece, failing),
          (rows > 2).then_some(2),
          "{rows} rows in pieces of {piece}"
        );

        // A single failure at the very end is still found.
        let last = |row: usize| (row + 1 == rows).then_some(row);
        assert_eq!(
          first_failure(rows, piece, last),
          rows.checked_sub(1),
          "{rows} rows in pieces of {piece}"
        );
      }
    }
  }

  #[test]
  fn one_thread_and_many_threads_report_the_same_row() -> Result<(), rayon::ThreadPoolBuildError> {
    for piece in [PARALLEL_ROWS, PARALLEL_TEXTS] {
      let rows = 16 * piece;
      let failing = |row: usize| (row >= 5 * piece + 7 && row % 2 == 1).then_some(row);

      for threads in [1, 2, 7] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

        assert_eq!(
          pool.install(|| first_failure(rows, piece, failing)),
          Some(5 * piece + 7),
          "{threads} threads, pieces of {piece}"
        );
      }
    }

    Ok(())
  }
}
