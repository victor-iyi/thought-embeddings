//! Building a dataset's tables a bounded batch of recordings at a time.
//!
//! Each batch is built on all cores, then appended in index order. A build therefore holds one batch's rows, however
//! many recordings and cores there are.

use std::ops::Range;

use rayon::prelude::*;
use the_store::Cancel;

use crate::error::ViewError;

// A build holds every row of the recordings it is working on. Sized by cores, a batch on a machine with many cores is
// the whole dataset; sized by rows, it holds the same amount whatever the machine. While epochs are built a row is a
// 64-byte candidate and its 40-byte epoch and segment rows, so a batch of this many rows holds 36 MiB of them (and the
// placement index beside them). One recording is itself built on all cores, so a batch of a single long recording
// still uses them.
/// The rows (anchors for epochs; unit events, fixation events and epochs for masks) a batch of recordings may hold
/// before it is closed.
pub(crate) const BATCH_ROWS: u64 = 1 << 18;

/// Consecutive index ranges over `weights`, each closed as soon as its weights reach `limit`: none is empty, and
/// together they cover every index in order.
pub(crate) fn batches(weights: &[u64], limit: u64) -> Vec<Range<usize>> {
  let mut ranges = Vec::new();
  let (mut first, mut held) = (0, 0_u64);

  for (index, &weight) in weights.iter().enumerate() {
    held = held.saturating_add(weight);

    if held >= limit {
      ranges.push(first..index + 1);
      (first, held) = (index + 1, 0);
    }
  }

  if first < weights.len() {
    ranges.push(first..weights.len());
  }

  ranges
}

/// Builds one item per entry of `weights` with `build`, and hands each to `append` in index order.
///
/// A batch of items is built at a time, on all cores; it is closed as soon as its weights reach [`BATCH_ROWS`], so
/// it can pass that by one item. `append` runs on the calling thread. `cancel` is polled before each batch and each item.
///
/// # Errors
///
/// The first error `build` or `append` returns, and [`ViewError::Cancelled`] once `cancel` fires; later batches are
/// then not built.
pub(crate) fn in_batches<T: Send>(
  weights: &[u64],
  cancel: &Cancel,
  build: impl Fn(usize) -> Result<T, ViewError> + Sync,
  mut append: impl FnMut(usize, T) -> Result<(), ViewError>,
) -> Result<(), ViewError> {
  for range in batches(weights, BATCH_ROWS) {
    cancel.check()?;

    let first = range.start;

    let items = range
      .into_par_iter()
      .map(|index| {
        cancel.check()?;

        build(index)
      })
      .collect::<Result<Vec<T>, ViewError>>()?;

    for (offset, item) in items.into_iter().enumerate() {
      append(first + offset, item)?;
    }
  }

  Ok(())
}

#[cfg(test)]
mod tests;
