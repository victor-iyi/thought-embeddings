//! Building a dataset's tables a bounded batch of recordings at a time.
//!
//! Each batch is built on all cores while the one before it is appended, in index order. A build therefore holds two
//! half-sized batches' rows, however many recordings and cores there are.

use std::ops::Range;

use rayon::prelude::*;
use the_store::Cancel;

use crate::error::ViewError;

pub(super) mod ahead;

// A build holds every row of the recordings it is working on. Sized by cores, a batch on a machine with many cores is
// the whole dataset; sized by rows, it holds the same amount whatever the machine. While epochs are built a row is a
// 64-byte candidate and its 40-byte epoch and segment rows, so a batch of this many rows holds 36 MiB of them (and the
// placement index beside them). One recording is itself built on all cores, so a batch of a single long recording
// still uses them.
/// The rows (anchors for epochs; unit events, fixation events and epochs for masks) a batch of recordings may hold
/// before it is closed.
pub(crate) const BATCH_ROWS: u64 = 1 << 18;

/// Rows at which a batch closes, so the two batches alive hold at most [`BATCH_ROWS`] rows.
pub(crate) const BATCH_CLOSE_ROWS: u64 = BATCH_ROWS / 2;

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
/// A batch of items is built at a time, on all cores, while the batch before it is appended: two batches are alive at
/// once. Each is closed as soon as its weights reach [`BATCH_CLOSE_ROWS`], so it can pass that by one item. `append`
/// runs on one thread at a time, not always the calling one, in index order. `cancel` is polled before each batch,
/// each item and each append.
///
/// # Errors
///
/// The error of the lowest index that `build` failed on within a batch, or the one `append` returned, and
/// [`ViewError::Cancelled`] once `cancel` fires; later batches are then not built. When appending batch `k` fails
/// while batch `k + 1` is built, the append's error is returned and the built batch dropped.
pub(crate) fn in_batches<T: Send>(
  weights: &[u64],
  cancel: &Cancel,
  build: impl Fn(usize) -> Result<T, ViewError> + Sync,
  mut append: impl FnMut(usize, T) -> Result<(), ViewError> + Send,
) -> Result<(), ViewError> {
  // One batch, built on all cores: its first index and its items, or the error of its lowest failing index.
  let build_batch = |range: Range<usize>| -> Result<(usize, Vec<T>), ViewError> {
    cancel.check()?;

    let first = range.start;

    let items: Vec<Result<T, ViewError>> = range
      .into_par_iter()
      .map(|index| {
        cancel.check()?;

        build(index)
      })
      .collect();

    Ok((first, items.into_iter().collect::<Result<Vec<T>, ViewError>>()?))
  };

  // One built batch, handed over item by item in index order.
  let append_batch = |(first, items): (usize, Vec<T>), append: &mut dyn FnMut(usize, T) -> Result<(), ViewError>| {
    for (offset, item) in items.into_iter().enumerate() {
      cancel.check()?;
      append(first + offset, item)?;
    }

    Ok::<(), ViewError>(())
  };

  let mut ranges = batches(weights, BATCH_CLOSE_ROWS).into_iter();

  let Some(range) = ranges.next() else {
    return Ok(());
  };

  let mut ready = build_batch(range)?;

  for range in ranges {
    // Neither side waits on the other: the append owns batch `k`, the build makes batch `k + 1`.
    let (appended, next) = rayon::join(|| append_batch(ready, &mut append), || build_batch(range));

    appended?;
    ready = next?;
  }

  append_batch(ready, &mut append)
}

#[cfg(test)]
mod tests;
